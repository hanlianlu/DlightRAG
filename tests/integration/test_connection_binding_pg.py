# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Personal Research bindings at the owner and actual PostgreSQL acceptance seams."""

from pathlib import Path
from typing import Any

import pytest

from dlightrag.adapters.postgres.connections import PGConnectionsStore
from dlightrag.application.connections.models import ConnectionCommand, McpDiscovery
from dlightrag.application.connections.service import Connections
from dlightrag.engine.credential_cipher import CredentialCipher
from tests.integration.run_runtime_pg_harness import isolated_run_runtime
from tests.integration.test_connections_pg import stored_catalogue


class CatalogueMcp:
    def __init__(self):
        from unittest.mock import AsyncMock

        self.call = AsyncMock(side_effect=AssertionError("Binding must not dispatch"))

    calls = 0
    description = "Accepted description"
    instructions: str | None = None

    async def discover(self, **kwargs):
        self.calls += 1
        return McpDiscovery(
            tools=(
                {
                    "name": "read",
                    "description": self.description,
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                },
            ),
            instructions=self.instructions,
        )

    async def list_resources(self, **_kwargs: Any) -> Any:
        from dlightrag.engine.agent.tools.contracts import (
            ToolResult,
        )

        return ToolResult.text("No MCP resources.")

    async def list_resource_templates(self, **_kwargs: Any) -> Any:
        from dlightrag.engine.agent.tools.contracts import (
            ToolResult,
        )

        return ToolResult.text("No MCP resource templates.")

    async def read_resource(self, **_kwargs: Any) -> Any:
        from dlightrag.engine.agent.tools.contracts import (
            ToolResult,
        )

        return ToolResult.text("page body")


async def enabled_connection(pool, owner="a", *, notifications=None):
    store = PGConnectionsStore(pool=pool, notifications=notifications)
    await store.initialize(validate_only=False)
    mcp = CatalogueMcp()
    service = Connections(store=store, mcp=mcp, cipher=CredentialCipher(None))
    view = await service.change(
        owner_id=owner,
        expected_revision="0",
        command=ConnectionCommand(
            kind="create", label="Fixture", endpoint="https://example.com/mcp"
        ),
    )
    identity = view.connections[0].connection_id
    for command in (
        ConnectionCommand(kind="probe", connection_id=identity),
        ConnectionCommand(kind="enable", connection_id=identity, consent_version=1),
    ):
        view = await service.change(
            owner_id=owner, expected_revision=view.revision, command=command
        )
    return service, store, mcp, view


@pytest.mark.asyncio
async def test_published_instructions_pin_with_the_generation_and_its_surface():
    """Discovery's initialize instructions are stored once and pinned as attributed data."""

    async with isolated_run_runtime("instructions") as (_, pool):
        store = PGConnectionsStore(pool=pool)
        await store.initialize(validate_only=False)
        mcp = CatalogueMcp()
        mcp.instructions = "Read the spec resource before creating pages."
        service = Connections(store=store, mcp=mcp, resources=mcp, cipher=CredentialCipher(None))
        view = await service.change(
            owner_id="a",
            expected_revision="0",
            command=ConnectionCommand(
                kind="create", label="Notion", endpoint="https://example.com/mcp"
            ),
        )
        identity = view.connections[0].connection_id
        for command in (
            ConnectionCommand(kind="probe", connection_id=identity),
            ConnectionCommand(kind="enable", connection_id=identity, consent_version=1),
        ):
            view = await service.change(
                owner_id="a", expected_revision=view.revision, command=command
            )

        bound = await service.bind_research(owner_id="a")

        assert bound.surface[0].token == "Notion"
        assert bound.surface[0].instructions == "Read the spec resource before creating pages."
        assert bound.bindings == ((await store.research_catalogues("a"))[0].binding,)
        # A second bind reads the pinned generation; it never discovers again.
        again = await service.bind_research(owner_id="a")
        assert again.bindings == bound.bindings
        assert again.surface == bound.surface
        assert mcp.calls == 1
        # The surface carries the instructions even without the resource transport: they
        # describe the Connection tools a Run inherits, not only the three shared reads.
        pinned_only = Connections(store=store, mcp=mcp, cipher=CredentialCipher(None))
        assert (await pinned_only.bind_research(owner_id="a")).surface == bound.surface


async def test_bind_research_is_owner_scoped_schema_exact_and_network_free():
    async with isolated_run_runtime("binding") as (_, pool):
        service, store, mcp, view = await enabled_connection(pool)
        bound = await service.bind_research(owner_id="a")
        assert mcp.calls == 1
        assert len(bound.bindings) == len(bound.tools) == 1
        assert bound.bindings[0].generation == view.connections[0].generation
        assert (
            bound.tools[0].definition.parameters == (await stored_catalogue(store))[0].input_schema
        )
        assert bound.tools[0].description == "Accepted description"
        assert bound.tools[0].replay_policy == "never"
        assert (await service.bind_research(owner_id="b")).tools == ()
        assert (await service.bind_research(owner_id="a")).bindings == bound.bindings
        assert mcp.calls == 1


@pytest.mark.asyncio
async def test_actual_accept_run_pins_restore_old_generation_and_prevent_gc():
    from dataclasses import replace
    from unittest.mock import AsyncMock
    from uuid import uuid7

    import asyncpg

    from dlightrag.engine.agent.run.bindings import (
        ResearchToolClaim,
        StaleConnectionBindingError,
    )
    from dlightrag.engine.agent.session.ids import IntentId
    from dlightrag.engine.agent.tools.contracts import ToolRuntime
    from tests.integration.run_runtime_pg_harness import run_envelope

    async with isolated_run_runtime("binding_accept") as (runs, pool):
        service, store, mcp, view = await enabled_connection(pool)
        bound = await service.bind_research(owner_id="a")
        envelope = run_envelope("answer", key="r1", owner="a", mode="research")
        envelope = replace(
            envelope,
            payload={
                **envelope.payload,
                "run_connection_bindings": [b.as_json() for b in bound.bindings],
            },
        )
        r1 = await runs.accept_run(
            envelope=envelope, run_id=str(uuid7()), connection_bindings=bound.bindings
        )
        mcp.description = "Future description"
        await service.change(
            owner_id="a",
            expected_revision=view.revision,
            command=ConnectionCommand(
                kind="probe", connection_id=view.connections[0].connection_id
            ),
        )
        future = await service.bind_research(owner_id="a")
        assert future.tools[0].name == bound.tools[0].name
        assert future.tools[0].description == "Future description"
        assert future.bindings[0].generation > bound.bindings[0].generation
        r2_envelope = replace(
            envelope,
            submission_key="r2",
            payload={
                **envelope.payload,
                "run_connection_bindings": [b.as_json() for b in future.bindings],
            },
        )
        r2 = await runs.accept_run(
            envelope=r2_envelope, run_id=str(uuid7()), connection_bindings=future.bindings
        )
        assert r2.run.run_id != r1.run.run_id
        replay = await runs.accept_run(
            envelope=envelope, run_id=str(uuid7()), connection_bindings=future.bindings
        )
        assert replay.replayed and replay.run.run_id == r1.run.run_id
        with pytest.raises(StaleConnectionBindingError):
            await runs.accept_run(
                envelope=replace(envelope, submission_key="stale"),
                run_id=str(uuid7()),
                connection_bindings=bound.bindings,
            )
        async with pool.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_answer_connection_pins") == 2
            assert (
                await conn.fetchval(
                    "SELECT generation FROM dlightrag_answer_connection_pins WHERE run_id=$1",
                    r1.run.run_id,
                )
                == bound.bindings[0].generation
            )
            assert (
                await conn.fetchval(
                    "SELECT generation FROM dlightrag_answer_connection_pins WHERE run_id=$1",
                    r2.run.run_id,
                )
                == future.bindings[0].generation
            )
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_runs") == 2
            with pytest.raises(asyncpg.ForeignKeyViolationError):
                await conn.execute(
                    "DELETE FROM dlightrag_connection_generations WHERE owner_id='a' AND generation=$1",
                    bound.bindings[0].generation,
                )
        restarted = Connections(
            store=PGConnectionsStore(pool=pool), mcp=mcp, cipher=CredentialCipher(None)
        )
        cancelled = AsyncMock()
        claim = ResearchToolClaim("a", r1.run.run_id, "worker", 7, cancelled)
        restored = await restarted.restore_research(bindings=bound.bindings, claim=claim)
        assert restored[0].definition == bound.tools[0].definition
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="accepted tool schema"):
            restored[0].input_model.model_validate({"owner_id": "b"})
        assert (
            await restored[0].execute(
                restored[0].input_model.model_validate({"path": "x"}),
                ToolRuntime("call", restored[0].name, IntentId.new(), "scope", AsyncMock()),
            )
        ).is_error
        assert mcp.calls == 2
        with pytest.raises(ValueError):
            await restarted.restore_research(
                bindings=bound.bindings, claim=replace(claim, owner_id="b")
            )
        await store.initialize(validate_only=True)


@pytest.mark.asyncio
async def test_web_turn_run_and_pins_share_actual_transaction_and_cascade():
    from dataclasses import replace
    from uuid import uuid7

    import asyncpg

    from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
    from tests.integration.run_runtime_pg_harness import run_envelope

    async with isolated_run_runtime("binding_web") as (runs, pool):
        service, _, _, _ = await enabled_connection(pool)
        bound = await service.bind_research(owner_id="a")
        web = PGWebConversationStore(pool=pool, run_store=runs)
        await web.initialize()
        envelope = run_envelope("answer", key=str(uuid7()), owner="a", mode="research")
        envelope = replace(
            envelope,
            payload={
                **envelope.payload,
                "run_connection_bindings": [b.as_json() for b in bound.bindings],
            },
        )
        conversation_id = str(uuid7())
        kwargs: dict[str, Any] = dict(
            principal_id="a",
            conversation_id=conversation_id,
            submission_id=envelope.submission_key,
            envelope=envelope,
            run_id=str(uuid7()),
            title_hint="Atomic",
            create_conversation=True,
            connection_bindings=bound.bindings,
        )
        async with pool.acquire() as conn:
            await conn.execute("""CREATE FUNCTION fail_pin() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'pin failure'; END $$;
                CREATE TRIGGER fail_pin BEFORE INSERT ON dlightrag_answer_connection_pins FOR EACH ROW EXECUTE FUNCTION fail_pin();""")
        with pytest.raises(asyncpg.RaiseError, match="pin failure"):
            await web.create_answer_turn(**kwargs)
        async with pool.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_runs") == 0
            assert await conn.fetchval("SELECT count(*) FROM web_conversations") == 0
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_answer_connection_pins") == 0
            await conn.execute("DROP TRIGGER fail_pin ON dlightrag_answer_connection_pins")
        result = await web.create_answer_turn(**kwargs)
        assert result is not None and not result.replayed
        replay = await web.create_answer_turn(**kwargs)
        assert (
            replay is not None
            and replay.replayed
            and replay.turn.run.run_id == result.turn.run.run_id
        )
        async with pool.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_answer_connection_pins") == 1
            assert await conn.fetchval("SELECT count(*) FROM web_conversations") == 1
            await conn.execute("DELETE FROM dlightrag_runs WHERE owner_id='a'")
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_answer_connection_pins") == 0


@pytest.mark.asyncio
async def test_snapshot_publication_gc_accept_race_cannot_leave_dangling_pin():
    import asyncio
    from dataclasses import replace
    from uuid import uuid7

    from dlightrag.engine.agent.run.bindings import StaleConnectionBindingError
    from tests.integration.run_runtime_pg_harness import run_envelope

    async with isolated_run_runtime("binding_gc") as (runs, pool):
        service, _, _, view = await enabled_connection(pool)
        bound = await service.bind_research(owner_id="a")
        old = bound.bindings[0]
        await service.change(
            owner_id="a",
            expected_revision=view.revision,
            command=ConnectionCommand(kind="probe", connection_id=old.connection_id),
        )
        envelope = run_envelope("answer", key="race", owner="a", mode="research")
        envelope = replace(
            envelope, payload={**envelope.payload, "run_connection_bindings": [old.as_json()]}
        )
        async with pool.acquire() as gc:
            async with gc.transaction():
                await gc.execute(
                    "SELECT 1 FROM dlightrag_connection_generations WHERE owner_id='a' AND generation=$1 FOR UPDATE",
                    old.generation,
                )
                await gc.execute(
                    "DELETE FROM dlightrag_connection_generations WHERE owner_id='a' AND generation=$1",
                    old.generation,
                )
                accept = asyncio.create_task(
                    runs.accept_run(
                        envelope=envelope, run_id=str(uuid7()), connection_bindings=bound.bindings
                    )
                )
                # It must reject the stale head even while GC holds the old generation.
                with pytest.raises(StaleConnectionBindingError):
                    await asyncio.wait_for(accept, timeout=2)
        async with pool.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_runs") == 0
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_answer_connection_pins") == 0
        fresh = await service.bind_research(owner_id="a")
        fresh_envelope = replace(
            envelope,
            payload={
                **envelope.payload,
                "run_connection_bindings": [b.as_json() for b in fresh.bindings],
            },
        )
        await runs.accept_run(
            envelope=fresh_envelope, run_id=str(uuid7()), connection_bindings=fresh.bindings
        )
        async with pool.acquire() as conn:
            assert (
                await conn.fetchval("SELECT generation FROM dlightrag_answer_connection_pins")
                == fresh.bindings[0].generation
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["application", "rest", "mcp", "web"])
@pytest.mark.parametrize(
    "identity,mode,expected",
    [
        ("none", "research", True),
        ("simple", "research", True),
        ("alice", "research", True),
        ("bob", "research", False),
        ("alice", "fast", False),
    ],
)
async def test_same_owner_binding_across_application_rest_mcp_and_web(
    test_config, monkeypatch, surface, identity, mode, expected
):
    import json
    from unittest.mock import AsyncMock
    from uuid import uuid7

    from httpx import ASGITransport, AsyncClient
    from mcp.types import CallToolResult, TextContent

    from dlightrag.adapters.http.rest.auth import get_current_user
    from dlightrag.adapters.http.server import create_app
    from dlightrag.adapters.mcp import server as mcp_server
    from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
    from dlightrag.application.access.principal import (
        UserContext,
        owner_id_from_user,
    )
    from dlightrag.application.access.scope import (
        RequestScope,
        request_scope_context,
    )
    from dlightrag.application.answer.execution.input import AnswerRunInput
    from dlightrag.application.answer.service.contracts import AnswerRequest
    from dlightrag.application.config.loading import set_config
    from dlightrag.application.web_conversations.service import (
        WebAnswerSubmission,
        WebConversationService,
    )
    from tests.integration.test_answer_run_api_pg import (
        _ALICE,
        _ANON,
        _BOB,
        _store_backed_application,
    )

    async with isolated_run_runtime("binding_surfaces") as (runs, pool):
        connection_owner = owner_id_from_user(_ANON if identity in {"none", "simple"} else _ALICE)
        connections, _, mcp, _ = await enabled_connection(pool, connection_owner)
        application = _store_backed_application(
            runs, test_config, bind_research=connections.bind_research
        )
        user = (
            _ANON
            if identity == "none"
            else _ALICE
            if identity == "alice"
            else _BOB
            if identity == "bob"
            else UserContext(user_id="shared", auth_mode="simple")
        )
        owner = owner_id_from_user(user)
        set_config(test_config)
        if surface == "application":
            created = await application.answers.runs.create(
                request=AnswerRequest(query="q", workspaces=("default",), mode=mode),
                owner_id=owner,
                caller=user,
            )
            run_id = created.run.run_id
        elif surface == "rest":
            app = create_app()
            app.state.application = application
            app.dependency_overrides[get_current_user] = lambda: user
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.post("/answer", json={"query": "q", "mode": mode})
                assert response.status_code == 202, response.text
                run_id = response.json()["run_id"]
        elif surface == "mcp":
            monkeypatch.setattr(
                mcp_server, "_ensure_application", AsyncMock(return_value=application)
            )
            with request_scope_context(
                RequestScope(user_id=user.user_id, auth_mode=user.auth_mode, claims=user.claims)
            ):
                result = await mcp_server.mcp_app.call_tool("answer", {"query": "q", "mode": mode})
                assert isinstance(result, CallToolResult)
                assert isinstance(result.content[0], TextContent)
                assert not result.is_error, result
                run_id = json.loads(result.content[0].text)["run_id"]
        else:
            web = WebConversationService(
                store=PGWebConversationStore(pool=pool, run_store=runs),
                answers=application.answers,
                max_attachments=8,
                cursor_secret=b"test",
            )
            result = await web.start_answer(
                user,
                conversation_id=None,
                submission_id=str(uuid7()),
                query="q",
                workspaces=("default",),
                mode=mode,
            )
            assert isinstance(result, WebAnswerSubmission)
            run_id = result.run.run_id
        record = await runs.get_run(owner_id=owner, run_id=run_id)
        assert record is not None
        decoded = AnswerRunInput.from_prepared_input(record.prepared_input)
        binding = await connections.bind_research(owner_id=connection_owner)
        assert decoded.run_connection_bindings == (binding.bindings if expected else ())
        assert decoded.agent_run_plan is not None
        personal = [t for t in decoded.agent_run_plan.tools if t.name == binding.tools[0].name]
        assert len(personal) == int(expected)
        if personal:
            from dlightrag.engine.agent.session.plan import AgentToolPlan

            assert personal[0] == AgentToolPlan.from_tool(binding.tools[0])
        async with pool.acquire() as conn:
            assert await conn.fetchval(
                "SELECT count(*) FROM dlightrag_answer_connection_pins WHERE owner_id=$1 AND run_id=$2",
                owner,
                record.run_id,
            ) == int(expected)
        assert mcp.calls == 1


@pytest.mark.asyncio
async def test_acceptance_locks_head_before_publication_and_gc_retains_pin():
    import asyncio
    from dataclasses import replace
    from uuid import uuid7

    import asyncpg

    from tests.integration.run_runtime_pg_harness import run_envelope

    async with isolated_run_runtime("binding_lock") as (runs, pool):
        service, _, _, view = await enabled_connection(pool)
        bound = await service.bind_research(owner_id="a")
        old = bound.bindings[0]
        envelope = run_envelope("answer", key="locked", owner="a", mode="research")
        envelope = replace(
            envelope, payload={**envelope.payload, "run_connection_bindings": [old.as_json()]}
        )
        async with pool.acquire() as accepting, pool.acquire() as observer:
            publication = None
            try:
                async with accepting.transaction():
                    await runs.accept_run_in(
                        accepting,
                        envelope=envelope,
                        run_id=str(uuid7()),
                        connection_bindings=bound.bindings,
                    )
                    publication = asyncio.create_task(
                        service.change(
                            owner_id="a",
                            expected_revision=view.revision,
                            command=ConnectionCommand(
                                kind="probe", connection_id=old.connection_id
                            ),
                        )
                    )
                    async with asyncio.timeout(3):
                        while not await observer.fetchval("""SELECT EXISTS(SELECT 1 FROM pg_stat_activity
                            WHERE datname=current_database() AND pid<>pg_backend_pid()
                            AND wait_event_type='Lock' AND query LIKE '%dlightrag_connection_heads%')"""):
                            await asyncio.sleep(0.01)
                    # None of the Run or pins is visible before the accepting commit.
                    assert await observer.fetchval("SELECT count(*) FROM dlightrag_runs") == 0
                    assert (
                        await observer.fetchval(
                            "SELECT count(*) FROM dlightrag_answer_connection_pins"
                        )
                        == 0
                    )
                    assert not publication.done()
                await asyncio.wait_for(publication, 3)
            finally:
                if publication is not None and not publication.done():
                    publication.cancel()
                    await asyncio.gather(publication, return_exceptions=True)
            with pytest.raises(asyncpg.ForeignKeyViolationError):
                await observer.execute(
                    "DELETE FROM dlightrag_connection_generations WHERE owner_id='a' AND generation=$1",
                    old.generation,
                )
            assert (
                await observer.fetchval("SELECT generation FROM dlightrag_answer_connection_pins")
                == old.generation
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["disable", "revoke", "delete"])
async def test_disable_reenable_or_retirement_cannot_accept_old_activation(mutation):
    from dataclasses import replace
    from uuid import uuid7

    from dlightrag.engine.agent.run.bindings import StaleConnectionBindingError
    from tests.integration.run_runtime_pg_harness import run_envelope

    async with isolated_run_runtime("binding_epoch") as (runs, pool):
        service, _, _, view = await enabled_connection(pool)
        old = await service.bind_research(owner_id="a")
        current = await service.change(
            owner_id="a",
            expected_revision=view.revision,
            command=ConnectionCommand(kind=mutation, connection_id=old.bindings[0].connection_id),
        )
        if mutation == "disable":
            await service.change(
                owner_id="a",
                expected_revision=current.revision,
                command=ConnectionCommand(
                    kind="enable", connection_id=old.bindings[0].connection_id, consent_version=1
                ),
            )
        envelope = run_envelope("answer", key="stale_epoch", owner="a", mode="research")
        envelope = replace(
            envelope,
            payload={
                **envelope.payload,
                "run_connection_bindings": [b.as_json() for b in old.bindings],
            },
        )
        with pytest.raises(StaleConnectionBindingError):
            await runs.accept_run(
                envelope=envelope, run_id=str(uuid7()), connection_bindings=old.bindings
            )
        async with pool.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_runs") == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["accept_run", "accept_run_in"])
@pytest.mark.parametrize("invalid", ["owner", "digest", "omitted_pins", "fast"])
async def test_every_accepting_path_validates_normalized_binding_before_commit(path, invalid):
    from dataclasses import replace
    from uuid import uuid7

    from dlightrag.engine.agent.run.bindings import StaleConnectionBindingError
    from tests.integration.run_runtime_pg_harness import run_envelope

    async with isolated_run_runtime("binding_invalid") as (runs, pool):
        service, _, _, _ = await enabled_connection(pool)
        bound = await service.bind_research(owner_id="a")
        bindings = bound.bindings
        if invalid == "owner":
            bindings = (replace(bindings[0], owner_id="b"),)
        elif invalid == "digest":
            bindings = (replace(bindings[0], catalogue_digest="0" * 64),)
        envelope = run_envelope(
            "answer", key="invalid", owner="a", mode="fast" if invalid == "fast" else "research"
        )
        envelope = replace(
            envelope,
            payload={
                **envelope.payload,
                "run_connection_bindings": [b.as_json() for b in bindings],
            },
        )
        if invalid == "omitted_pins":
            bindings = ()
        with pytest.raises((ValueError, StaleConnectionBindingError)):
            if path == "accept_run_in":
                async with pool.acquire() as conn, conn.transaction():
                    await runs.accept_run_in(
                        conn, envelope=envelope, run_id=str(uuid7()), connection_bindings=bindings
                    )
            else:
                await getattr(runs, path)(
                    envelope=envelope, run_id=str(uuid7()), connection_bindings=bindings
                )
        async with pool.acquire() as conn:
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_runs") == 0
            assert await conn.fetchval("SELECT count(*) FROM dlightrag_answer_connection_pins") == 0


@pytest.mark.asyncio
async def test_pinned_tool_labels_resolve_a_run_and_survive_connection_deletion():
    """A live Run names its Connection tools, and a pin keeps that name readable.

    The label is read-time truth: the Run pins a generation, while the name comes
    from the Connection head, which tombstoning preserves. Deleting the Connection
    therefore changes nothing for a Run that already accepted it.
    """
    from dataclasses import replace
    from uuid import uuid7

    from tests.integration.run_runtime_pg_harness import run_envelope

    async with isolated_run_runtime("binding_labels") as (runs, pool):
        service, store, mcp, view = await enabled_connection(pool)
        bound = await service.bind_research(owner_id="a")
        local_name = bound.tools[0].name
        envelope = run_envelope("answer", key="r1", owner="a", mode="research")
        envelope = replace(
            envelope,
            payload={
                **envelope.payload,
                "run_connection_bindings": [b.as_json() for b in bound.bindings],
            },
        )
        pinned = await runs.accept_run(
            envelope=envelope, run_id=str(uuid7()), connection_bindings=bound.bindings
        )
        unpinned = await runs.accept_run(
            envelope=run_envelope("answer", key="r2", owner="a", mode="research"),
            run_id=str(uuid7()),
            connection_bindings=(),
        )

        labels = await service.pinned_tool_labels(owner_id="a", run_id=pinned.run.run_id)
        assert labels == {local_name: "Fixture · read"}
        assert await service.pinned_tool_labels(owner_id="a", run_id=unpinned.run.run_id) == {}
        assert await service.pinned_tool_labels(owner_id="b", run_id=pinned.run.run_id) == {}

        deleted = ConnectionCommand(kind="delete", connection_id=view.connections[0].connection_id)
        await service.change(
            owner_id="a",
            expected_revision=(await service.read(owner_id="a")).revision,
            command=deleted,
        )

        assert await service.pinned_tool_labels(owner_id="a", run_id=pinned.run.run_id) == {
            local_name: "Fixture · read"
        }


@pytest.mark.asyncio
async def test_like_labelled_connections_bind_apart_and_a_rename_leaves_pins_alone():
    """Tool names are readable and unique across a Run, and pinned with its generations.

    Both servers publish `read`, which is also a built-in tool's name, under one label; the
    later publication takes a hashed Connection part, so the Run's whole tool set holds each
    name once. A rename reaches the next publication and never a Run that already accepted.
    """
    import hashlib
    from dataclasses import replace
    from unittest.mock import AsyncMock
    from uuid import uuid7

    from dlightrag.agent_modules.connections.module import ConnectionsPin
    from dlightrag.engine.agent.run.bindings import ResearchToolClaim
    from dlightrag.engine.agent.run.composer import compose
    from dlightrag.engine.agent.run.contract import NO_FACTS
    from tests.integration.run_runtime_pg_harness import run_envelope
    from tests.support.modules import registry_of
    from tests.support.tool_shapes import ToolShape

    owner: dict[str, Any] = {"owner_id": "a"}

    async with isolated_run_runtime("binding_names") as (runs, pool):
        store = PGConnectionsStore(pool=pool)
        await store.initialize(validate_only=False)
        service = Connections(store=store, mcp=CatalogueMcp(), cipher=CredentialCipher(None))

        async def command(**fields: Any) -> set[str]:
            view = await service.change(
                **owner,
                expected_revision=(await service.read(**owner)).revision,
                command=ConnectionCommand(**fields),
            )
            return {item.connection_id for item in view.connections}

        async def connect(label: str) -> str:
            before = {item.connection_id for item in (await service.read(**owner)).connections}
            created = await command(kind="create", label=label, endpoint="https://example.com/mcp")
            (identity,) = created - before
            await command(kind="probe", connection_id=identity)
            await command(kind="enable", connection_id=identity, consent_version=1)
            return identity

        async def names() -> tuple[Any, dict[str, str]]:
            bound = await service.bind_research(**owner)
            # One tool per catalogue, in binding order.
            return bound, {
                binding.connection_id: tool.name
                for binding, tool in zip(bound.bindings, bound.tools, strict=True)
            }

        first, second = await connect("Notion"), await connect("Notion")
        hashed = f"mcp__Notion_{hashlib.sha256(second.encode()).hexdigest()[:6]}__read"
        bound, accepted = await names()
        assert accepted == {first: "mcp__Notion__read", second: hashed}
        run_tools = [
            tool.name
            for tool in compose(
                registry_of(ToolShape(environment=True), Path()),
                {
                    "corpus": NO_FACTS,
                    "resources": NO_FACTS,
                    "environment": NO_FACTS,
                    "connections": ConnectionsPin(tools=tuple(bound.tools)),
                },
            ).declarations
        ]
        assert {"read", "mcp__Notion__read", hashed} <= set(run_tools)
        assert len(run_tools) == len(set(run_tools))

        envelope = run_envelope("answer", key="r1", owner="a", mode="research")
        envelope = replace(
            envelope,
            payload={
                **envelope.payload,
                "run_connection_bindings": [b.as_json() for b in bound.bindings],
            },
        )
        accepted_run = await runs.accept_run(
            envelope=envelope, run_id=str(uuid7()), connection_bindings=bound.bindings
        )

        await command(kind="edit", connection_id=first, label="Work Notion")
        assert (await names())[1] == accepted
        await command(kind="probe", connection_id=first)
        assert (await names())[1] == {first: "mcp__Work_Notion__read", second: hashed}
        # Once no other Connection publishes under the label, the next publication drops the hash.
        await command(kind="probe", connection_id=second)
        assert (await names())[1] == {first: "mcp__Work_Notion__read", second: "mcp__Notion__read"}

        restored = await service.restore_research(
            bindings=bound.bindings,
            claim=ResearchToolClaim("a", accepted_run.run.run_id, "worker", 7, AsyncMock()),
        )
        assert sorted(tool.name for tool in restored) == sorted(accepted.values())


@pytest.mark.asyncio
async def test_a_connection_keeps_its_part_while_its_head_has_no_catalogue():
    """A bearer save leaves the head without a catalogue until a probe publishes one.

    The Connection's latest catalogue still holds its part meanwhile, so a like-labelled
    Connection refreshed in that gap keeps its hash instead of taking the readable part,
    and the hash never moves from one Connection to the other.
    """
    import hashlib

    from pydantic import SecretStr

    from dlightrag.engine.credential_cipher import CredentialCipher
    from tests.unit.test_connections_config import KEYRING

    class SwitchableMcp(CatalogueMcp):
        down: frozenset[str] = frozenset()

        async def discover(self, **kwargs):
            if kwargs["endpoint"] in self.down:
                raise RuntimeError("discovery unavailable")
            return await super().discover(**kwargs)

    owner: dict[str, Any] = {"owner_id": "a"}

    async with isolated_run_runtime("binding_parts") as (_, pool):
        store = PGConnectionsStore(pool=pool)
        await store.initialize(validate_only=False)
        mcp = SwitchableMcp()
        service = Connections(store=store, mcp=mcp, cipher=CredentialCipher(SecretStr(KEYRING)))

        async def command(**fields: Any) -> None:
            await service.change(
                **owner,
                expected_revision=(await service.read(**owner)).revision,
                command=ConnectionCommand(**fields),
            )

        async def published() -> dict[str, list[str]]:
            _, items = await store.read("a")
            return {
                item.connection_id: [tool.local_name for tool in item.catalogue] for item in items
            }

        identities = []
        for endpoint in ("https://a.example/mcp", "https://b.example/mcp"):
            before = set(await published())
            await command(kind="create", label="Notion", endpoint=endpoint)
            (identity,) = set(await published()) - before
            await command(kind="probe", connection_id=identity)
            identities.append(identity)
        first, second = identities
        hashed = f"mcp__Notion_{hashlib.sha256(second.encode()).hexdigest()[:6]}__read"
        assert await published() == {first: ["mcp__Notion__read"], second: [hashed]}

        mcp.down = frozenset({"https://a.example/mcp"})
        await service.replace_bearer(**owner, connection_id=first, bearer=SecretStr("token"))
        assert (await published())[first] == []
        await command(kind="probe", connection_id=second)
        assert (await published())[second] == [hashed]

        mcp.down = frozenset()
        await command(kind="probe", connection_id=first)
        assert await published() == {first: ["mcp__Notion__read"], second: [hashed]}
