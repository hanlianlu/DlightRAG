# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model Connections: what an administrator does with them, and what never leaves them."""

import asyncio
import hashlib
import json
import logging
import socket
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import pytest
from pydantic import SecretStr

from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationNotFoundError,
)
from dlightrag.application.model_connections.bindings import BoundUse
from dlightrag.application.model_connections.checks import ConnectionChecker
from dlightrag.application.model_connections.models import (
    ModelConnectionsReadOnlyError,
    RotationFailure,
)
from dlightrag.application.model_connections.secret import (
    MODEL_CONNECTION_LABEL,
    ConnectionSecret,
)
from dlightrag.application.model_connections.service import ModelConnections
from dlightrag.application.model_connections.uses import ChatUse, EmbeddingUse, WebUse
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.credential_cipher import CredentialCipher
from dlightrag.engine.endpoint_policy import EndpointPolicy
from tests.support.dns import public_dns
from tests.support.model_connections import (
    MemoryModelConnectionsStore,
    ProviderCalls,
    fake_providers,
    ring,
)

KEY = "sk-test-0123456789"
NEW_KEY = "sk-rotated-9876543210"
ENDPOINT = "https://api.deepseek.com"


def secret(key: str = KEY, **headers: str) -> ConnectionSecret:
    return ConnectionSecret(
        keys=(SecretStr(key),), headers={name: SecretStr(value) for name, value in headers.items()}
    )


def build(
    store: MemoryModelConnectionsStore,
    cipher: CredentialCipher | None = None,
    *,
    policy: EndpointPolicy | None = None,
    head_uses: Callable[[str], Sequence[BoundUse]] = lambda _connection_id: (),
    read_only: bool = False,
) -> ModelConnections:
    return ModelConnections(
        store=store,
        cipher=cipher or ring("old", "old"),
        endpoint_policy=policy or EndpointPolicy(),
        checker=ConnectionChecker(scheduler=ModelScheduler(max_concurrency=4)),
        head_uses=head_uses,
        read_only=read_only,
    )


@pytest.fixture
def store() -> MemoryModelConnectionsStore:
    return MemoryModelConnectionsStore()


@pytest.fixture
def service(store: MemoryModelConnectionsStore) -> ModelConnections:
    return build(store)


@pytest.fixture
def providers(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    return fake_providers(monkeypatch)


#: Where a name leads, as a resolver answers it: private addresses a public name may hide.
LEADS_TO = {
    "127.0.0.1.nip.io": "127.0.0.1",
    "metadata.google.internal": "169.254.169.254",
    "host.docker.internal": "192.168.65.254",
}


@pytest.fixture(autouse=True)
def resolver(monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve(host: str, port: int, *args: Any, **kwargs: Any) -> list[Any]:
        if host in LEADS_TO:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (LEADS_TO[host], port))]
        return public_dns(host, port, *args, **kwargs)

    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", resolve)


class Unauthorized(Exception):
    status_code = 401


async def test_a_connection_is_sealed_to_itself_and_to_its_version(
    store: MemoryModelConnectionsStore, service: ModelConnections
) -> None:
    view = await service.create(
        name="DeepSeek", base_url=ENDPOINT, secret=secret(Authorization="Bearer t"), actor="admin"
    )

    envelope = store.secrets[view.connection_id].envelope
    document = json.loads(
        ring("old", "old")
        .open(envelope, label=MODEL_CONNECTION_LABEL, binding=(view.connection_id, "1"))
        .get_secret_value()
    )
    assert document == {"keys": [KEY], "headers": {"Authorization": "Bearer t"}}
    assert view.key_tag == hashlib.sha256(KEY.encode()).hexdigest()[:6]
    assert view.host == "api.deepseek.com"


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://user:pass@api.example.com/v1",
        "http://api.example.com/v1",
        "https://127.0.0.1/v1",
        "https://localhost:8000/v1",
        "https://api.example.com/v1?api_key=abc",
        "https://api.example.com/v1#fragment",
        "ftp://api.example.com",
        # A host the text does not state as an address, and a resolver reads as one.
        "https://2130706433/v1",
        "https://127.1/v1",
        "https://0x7f000001/v1",
        # A name that leads to a private address.
        "https://127.0.0.1.nip.io/v1",
        "https://metadata.google.internal/computeMetadata",
        "https://host.docker.internal:8000/v1",
    ],
)
async def test_an_endpoint_the_deployments_policy_refuses_makes_no_connection(
    store: MemoryModelConnectionsStore, service: ModelConnections, endpoint: str
) -> None:
    with pytest.raises(ApplicationInputError) as refused:
        await service.create(name="Gateway", base_url=endpoint, secret=secret(), actor="admin")

    assert store.rows == {}
    assert endpoint not in str(refused.value)


async def test_a_host_that_does_not_resolve_makes_no_connection(
    store: MemoryModelConnectionsStore, service: ModelConnections, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unknown(host: str, port: int, *args: Any, **kwargs: Any) -> list[Any]:
        raise socket.gaierror("unknown host")

    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", unknown)

    with pytest.raises(ApplicationInputError, match="resolvable"):
        await service.create(
            name="Nowhere",
            base_url="https://gateway.example.com/v1",
            secret=secret(),
            actor="admin",
        )

    assert store.rows == {}


async def test_a_single_operator_may_allow_a_private_host_that_a_saas_refuses(
    store: MemoryModelConnectionsStore,
) -> None:
    local = EndpointPolicy(allow_private_hosts=("host.docker.internal",), require_https=False)

    view = await build(store, policy=local).create(
        name="Local vLLM",
        base_url="http://host.docker.internal:8000/v1",
        secret=secret(),
        actor="admin",
    )

    assert view.host == "host.docker.internal:8000"
    with pytest.raises(ApplicationInputError):
        await build(store).create(
            name="Local vLLM",
            base_url="https://host.docker.internal:8000/v1",
            secret=secret(),
            actor="admin",
        )


async def test_a_key_is_never_sent_to_a_host_the_policy_no_longer_admits(
    store: MemoryModelConnectionsStore, providers: ProviderCalls
) -> None:
    lenient = EndpointPolicy(allow_private_hosts=("10.0.0.5",), require_https=False)
    view = await build(store, policy=lenient).create(
        name="Internal", base_url="http://10.0.0.5:8000/v1", secret=secret(), actor="admin"
    )
    strict = build(store)

    for attempt in (
        strict.check(view.connection_id, use=ChatUse(provider="openai", model="m"), actor="admin"),
        strict.rotate(
            view.connection_id,
            secret=secret(NEW_KEY),
            use=ChatUse(provider="openai", model="m"),
            actor="admin",
        ),
    ):
        with pytest.raises(ApplicationInputError):
            await attempt

    assert providers.chat == []
    assert store.rows[view.connection_id].secret_version == 1


async def test_rotation_seals_a_new_secret_one_version_on_and_clears_the_check(
    store: MemoryModelConnectionsStore, service: ModelConnections, providers: ProviderCalls
) -> None:
    view = await service.create(name="Exa", base_url=None, secret=secret(), actor="admin")
    await service.check(view.connection_id, use=WebUse(adapter="exa"), actor="admin")
    assert store.rows[view.connection_id].last_check is not None

    result = await service.rotate(
        view.connection_id, secret=secret(NEW_KEY), use=None, actor="admin"
    )

    assert result.failures == ()
    assert result.connection.secret_version == 2
    assert result.connection.last_check is None
    assert result.connection.key_tag == hashlib.sha256(NEW_KEY.encode()).hexdigest()[:6]
    envelope = store.secrets[view.connection_id].envelope
    opened = ring("old", "old").open(
        envelope, label=MODEL_CONNECTION_LABEL, binding=(view.connection_id, "2")
    )
    assert json.loads(opened.get_secret_value())["keys"] == [NEW_KEY]


async def test_a_rotation_that_fails_its_check_is_still_saved_and_names_the_call(
    store: MemoryModelConnectionsStore, service: ModelConnections, providers: ProviderCalls
) -> None:
    view = await service.create(name="Exa", base_url=None, secret=secret(), actor="admin")
    providers.fail_with = Unauthorized(f"bad key {NEW_KEY}")

    result = await service.rotate(
        view.connection_id, secret=secret(NEW_KEY), use=WebUse(adapter="exa"), actor="admin"
    )

    # The rotation named its own use, which the published bindings do not make: it has no place.
    assert result.failures == (RotationFailure(None, "unauthorized"),)
    assert result.connection.secret_version == 2
    assert result.connection.last_check is not None
    assert result.connection.last_check.outcome == "failed"
    assert result.connection.last_check.error_class == "unauthorized"
    assert [entry.action for entry in store.audit] == ["create", "rotate", "check"]


async def test_a_rotation_whose_use_does_not_fit_the_connection_saves_nothing(
    store: MemoryModelConnectionsStore, service: ModelConnections, providers: ProviderCalls
) -> None:
    view = await service.create(
        name="Gateway", base_url="https://gateway.example.com", secret=secret(), actor="admin"
    )

    with pytest.raises(ApplicationInputError, match="api.exa.ai"):
        await service.rotate(
            view.connection_id, secret=secret(NEW_KEY), use=WebUse(adapter="exa"), actor="admin"
        )

    assert store.rows[view.connection_id].secret_version == 1
    assert [entry.action for entry in store.audit] == ["create"]


def calls(connection_id: str, *places: tuple[str, Any]) -> Callable[[str], Sequence[BoundUse]]:
    """How the published bindings call one Connection: each place, and the wire it calls it over."""
    return lambda _connection_id: tuple(
        BoundUse(where, connection_id, use) for where, use in places
    )


async def test_a_rotation_without_a_use_checks_every_wire_the_published_bindings_make_and_names_each_place(
    store: MemoryModelConnectionsStore, providers: ProviderCalls
) -> None:
    chat = ChatUse(provider="openai", model="deepseek-flash")
    service = build(
        store,
        head_uses=calls(
            "unused",
            ("chat.default", chat),
            ("chat.roles.extract", chat),
            ("web.search[1]", WebUse(adapter="deepseek")),
        ),
    )
    view = await service.create(name="DeepSeek", base_url=None, secret=secret(), actor="admin")
    providers.fail_with = Unauthorized("nope")

    result = await service.rotate(
        view.connection_id, secret=secret(NEW_KEY), use=None, actor="admin"
    )

    # One call for each wire, however many places make it, and a failure for each place.
    assert len(providers.chat) == 1 and len(providers.web) == 1
    assert result.failures == (
        RotationFailure("chat.default", "unauthorized"),
        RotationFailure("chat.roles.extract", "unauthorized"),
        RotationFailure("web.search[1]", "unauthorized"),
    )
    # What shows is what is stored, whichever of the concurrent checks wrote last.
    assert result.connection.last_check == store.rows[view.connection_id].last_check


async def test_a_rotation_that_names_a_use_the_bindings_call_says_where(
    store: MemoryModelConnectionsStore, providers: ProviderCalls
) -> None:
    exa = WebUse(adapter="exa")
    service = build(
        store, head_uses=calls("unused", ("web.search[0]", exa), ("web.extract[0]", exa))
    )
    view = await service.create(name="Exa", base_url=None, secret=secret(), actor="admin")
    providers.fail_with = Unauthorized("nope")

    result = await service.rotate(
        view.connection_id, secret=secret(NEW_KEY), use=exa, actor="admin"
    )

    assert [failure.where for failure in result.failures] == ["web.search[0]", "web.extract[0]"]


async def test_a_check_that_cannot_be_recorded_stops_the_others_of_a_rotation(
    store: MemoryModelConnectionsStore, providers: ProviderCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = build(
        store,
        head_uses=calls(
            "unused",
            ("chat.default", ChatUse(provider="openai", model="deepseek-flash")),
            ("web.search[0]", WebUse(adapter="exa")),
        ),
    )
    view = await service.create(name="Keys", base_url=None, secret=secret(), actor="admin")
    providers.web_gate = asyncio.Barrier(2)  # the Web check waits for a call that never comes

    async def refuse(*_: Any, **__: Any) -> None:
        raise ApplicationConflictError("the store is gone")

    monkeypatch.setattr(store, "record_check", refuse)

    async with asyncio.timeout(5):
        with pytest.raises(ApplicationConflictError, match="the store is gone"):
            await service.rotate(
                view.connection_id, secret=secret(NEW_KEY), use=None, actor="admin"
            )


async def test_a_connection_the_published_bindings_call_is_not_retired(
    store: MemoryModelConnectionsStore,
) -> None:
    service = build(store, head_uses=calls("unused", ("web.search[0]", WebUse(adapter="exa"))))
    view = await service.create(name="Exa", base_url=None, secret=secret(), actor="admin")

    with pytest.raises(ApplicationConflictError, match="still call this Connection"):
        await service.retire(view.connection_id, actor="admin")

    assert store.rows[view.connection_id].state == "active"


async def test_revocation_erases_the_secret_at_once_and_ends_every_use_of_it(
    store: MemoryModelConnectionsStore, service: ModelConnections, providers: ProviderCalls
) -> None:
    view = await service.create(name="Exa", base_url=None, secret=secret(), actor="admin")

    revoked = await service.revoke(view.connection_id, actor="admin")

    assert revoked.state == "revoked" and revoked.key_tag is None
    assert revoked.secret_version == 2
    assert view.connection_id not in store.secrets
    for attempt in (
        service.check(view.connection_id, use=WebUse(adapter="exa"), actor="admin"),
        service.rotate(view.connection_id, secret=secret(NEW_KEY), use=None, actor="admin"),
        service.retire(view.connection_id, actor="admin"),
        service.revoke(view.connection_id, actor="admin"),
    ):
        with pytest.raises(ApplicationConflictError):
            await attempt
    assert providers.web == []


async def test_retiring_changes_the_state_and_keeps_the_secret(
    store: MemoryModelConnectionsStore, service: ModelConnections
) -> None:
    view = await service.create(name="Exa", base_url=None, secret=secret(), actor="admin")

    retired = await service.retire(view.connection_id, actor="admin")

    assert retired.state == "retired" and retired.secret_version == 1
    assert view.connection_id in store.secrets
    with pytest.raises(ApplicationConflictError):
        await service.retire(view.connection_id, actor="admin")
    with pytest.raises(ApplicationConflictError):
        await service.rotate(view.connection_id, secret=secret(NEW_KEY), use=None, actor="admin")
    assert (await service.revoke(view.connection_id, actor="admin")).state == "revoked"


async def test_a_name_is_a_label_and_the_endpoint_never_changes(
    service: ModelConnections,
) -> None:
    view = await service.create(name="DeepSeek", base_url=ENDPOINT, secret=secret(), actor="admin")

    renamed = await service.rename(view.connection_id, name="  DeepSeek team  ", actor="admin")

    assert renamed.name == "DeepSeek team" and renamed.host == view.host
    with pytest.raises(ApplicationInputError):
        await service.rename(view.connection_id, name="  ", actor="admin")
    with pytest.raises(ApplicationNotFoundError):
        await service.read("not-a-connection")


async def test_a_replica_that_may_only_read_changes_nothing(
    store: MemoryModelConnectionsStore, providers: ProviderCalls
) -> None:
    view = await build(store).create(name="Exa", base_url=None, secret=secret(), actor="admin")
    replica = build(store, read_only=True)

    assert [item.connection_id for item in await replica.list_connections()] == [view.connection_id]
    for attempt in (
        replica.create(name="Another", base_url=None, secret=secret(), actor="admin"),
        replica.rename(view.connection_id, name="Renamed", actor="admin"),
        replica.rotate(view.connection_id, secret=secret(NEW_KEY), use=None, actor="admin"),
        replica.check(view.connection_id, use=WebUse(adapter="exa"), actor="admin"),
        replica.retire(view.connection_id, actor="admin"),
        replica.revoke(view.connection_id, actor="admin"),
    ):
        with pytest.raises(ModelConnectionsReadOnlyError):
            await attempt
    assert [entry.action for entry in store.audit] == ["create"]


async def test_a_check_is_recorded_against_the_secret_it_was_made_with(
    store: MemoryModelConnectionsStore, service: ModelConnections, providers: ProviderCalls
) -> None:
    view = await service.create(name="Exa", base_url=None, secret=secret(), actor="admin")
    rotating = service._checker.run

    async def rotated_while_checking(*arguments, **options):  # type: ignore[no-untyped-def]
        result = await rotating(*arguments, **options)
        store.rows[view.connection_id] = replace(store.rows[view.connection_id], secret_version=2)
        return result

    service._checker.run = rotated_while_checking  # type: ignore[method-assign]

    with pytest.raises(ApplicationConflictError, match="changed while"):
        await service.check(view.connection_id, use=WebUse(adapter="exa"), actor="admin")

    assert store.rows[view.connection_id].last_check is None


async def test_keys_a_lost_ring_cannot_open_are_entered_again_by_rotation(
    store: MemoryModelConnectionsStore, providers: ProviderCalls
) -> None:
    view = await build(store).create(name="Exa", base_url=None, secret=secret(), actor="admin")
    replacement = build(store, ring("new", "new"))

    with pytest.raises(ApplicationConflictError, match="rotate the Connection"):
        await replacement.check(view.connection_id, use=WebUse(adapter="exa"), actor="admin")
    rotated = await replacement.rotate(
        view.connection_id, secret=secret(NEW_KEY), use=WebUse(adapter="exa"), actor="admin"
    )

    assert (
        rotated.connection.last_check is not None and rotated.connection.last_check.outcome == "ok"
    )
    assert providers.web == [("exa", NEW_KEY)]


async def test_every_change_leaves_an_audit_row_and_one_log_line_with_the_same_fields(
    store: MemoryModelConnectionsStore,
    service: ModelConnections,
    providers: ProviderCalls,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    view = await service.create(name="Exa", base_url=None, secret=secret(), actor="alice")
    await service.rename(view.connection_id, name="Exa team", actor="bob")
    await service.check(view.connection_id, use=WebUse(adapter="exa"), actor="alice")
    await service.rotate(view.connection_id, secret=secret(NEW_KEY), use=None, actor="bob")
    await service.retire(view.connection_id, actor="alice")
    await service.revoke(view.connection_id, actor="bob")

    assert [(entry.action, entry.actor) for entry in store.audit] == [
        ("create", "alice"),
        ("rename", "bob"),
        ("check", "alice"),
        ("rotate", "bob"),
        ("retire", "alice"),
        ("revoke", "bob"),
    ]
    assert [entry.secret_version for entry in store.audit] == [1, None, 1, 2, None, 3]
    lines = [
        json.loads(record.getMessage().removeprefix("model_config_audit "))
        for record in caplog.records
        if record.getMessage().startswith("model_config_audit ")
    ]
    assert [line["action"] for line in lines] == [entry.action for entry in store.audit]
    assert {line["subject"] for line in lines} == {view.connection_id}
    checked = next(line for line in lines if line["action"] == "check")
    assert checked["check_result"]["outcome"] == "ok" and set(checked["check_result"]) == {
        "outcome",
        "latency_ms",
        "error_class",
    }


async def test_no_key_header_value_or_envelope_reaches_a_view_a_log_an_audit_row_or_an_error(
    store: MemoryModelConnectionsStore,
    service: ModelConnections,
    providers: ProviderCalls,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    header_value = "Bearer gateway-secret-value"
    seen: list[str] = []

    view = await service.create(
        name="Gateway",
        base_url="https://gateway.example.com/v1",
        secret=secret(Authorization=header_value),
        actor="admin",
    )
    seen.append(repr(await service.list_connections()))
    providers.fail_with = Unauthorized(f"rejected {KEY} and {header_value}")
    checked = await service.check(
        view.connection_id,
        use=ChatUse(provider="openai", model="gpt-test"),
        actor="admin",
    )
    seen.append(repr(checked))
    for refused in (
        lambda: ConnectionSecret(keys=(SecretStr(KEY), SecretStr(KEY))),
        lambda: ConnectionSecret(keys=(SecretStr(f"{KEY} spaced"),)),
        lambda: ConnectionSecret(keys=(SecretStr(KEY),), headers={"Host": SecretStr(header_value)}),
        lambda: ConnectionSecret(keys=(SecretStr(KEY),), headers={"X-Key": SecretStr("\x00")}),
    ):
        with pytest.raises(ValueError) as error:
            refused()
        seen.append(str(error.value))
    with pytest.raises(ApplicationInputError) as unfit:
        await service.check(
            view.connection_id, use=EmbeddingUse(provider="voyage", model="m", dim=8), actor="admin"
        )
    seen.append(str(unfit.value))
    seen.extend(entry.__repr__() for entry in store.audit)
    seen.extend(record.getMessage() for record in caplog.records)
    seen.append(repr(store.secrets[view.connection_id]))
    seen.append(checked.last_check.model_dump_json() if checked.last_check else "")
    envelope = store.secrets[view.connection_id].envelope

    text = "\n".join(seen)
    assert KEY not in text and "gateway-secret-value" not in text and envelope not in text
    assert checked.last_check is not None and checked.last_check.error_class == "unauthorized"


async def test_listing_exposes_every_key_tag_and_granular_rotation_keeps_replaces_appends_and_removes(
    store: MemoryModelConnectionsStore, service: ModelConnections
) -> None:
    from dlightrag.application.model_connections.secret import KeySlot, SecretSealer, key_tag_of

    k1, k2, k3 = "sk-exa-one-11111111", "sk-exa-two-22222222", "sk-exa-three-33333333"
    k2_new, k4 = "sk-exa-two-rotated-9", "sk-exa-four-44444444"
    t1, t2, t3 = key_tag_of(k1), key_tag_of(k2), key_tag_of(k3)
    t2_new, t4 = key_tag_of(k2_new), key_tag_of(k4)

    created = await service.create(
        name="Exa",
        base_url=None,
        secret=ConnectionSecret(
            keys=(SecretStr(k1), SecretStr(k2), SecretStr(k3)),
            headers={"X-Org": SecretStr("acme")},
        ),
        actor="admin",
    )
    assert created.key_tag == t1
    assert created.key_tags == (t1, t2, t3)

    listed = await service.list_connections()
    assert len(listed) == 1
    assert listed[0].key_tags == (t1, t2, t3)
    assert all(raw not in repr(listed) for raw in (k1, k2, k3))

    # Replace key 2, append key 4, and preserve keys 1 & 3 plus existing headers without re-entering them.
    rotated = await service.rotate(
        created.connection_id,
        key_slots=(
            KeySlot(keep=t1),
            KeySlot(replace=SecretStr(k2_new)),
            KeySlot(keep=t3),
            KeySlot(replace=SecretStr(k4)),
        ),
        keep_headers=True,
        use=None,
        actor="admin",
    )
    assert rotated.connection.key_tag == t1
    assert rotated.connection.key_tags == (t1, t2_new, t3, t4)

    sealed = store.secrets[created.connection_id]
    opened = SecretSealer(service._sealer._cipher).open(  # pyright: ignore[reportPrivateUsage]
        sealed.envelope,
        connection_id=created.connection_id,
        secret_version=rotated.connection.secret_version,
    )
    assert [item.get_secret_value() for item in opened.keys] == [k1, k2_new, k3, k4]
    assert {name: val.get_secret_value() for name, val in opened.headers.items()} == {
        "X-Org": "acme"
    }

    # Remove keys 2 and 4 while keeping 1 and 3.
    trimmed = await service.rotate(
        created.connection_id,
        key_slots=(KeySlot(keep=t1), KeySlot(keep=t3)),
        keep_headers=True,
        use=None,
        actor="admin",
    )
    assert trimmed.connection.key_tags == (t1, t3)

    # Stale tag is rejected with conflict; duplicating a kept key is rejected as invalid input.
    with pytest.raises(ApplicationConflictError, match=t2):
        await service.rotate(
            created.connection_id,
            key_slots=(KeySlot(keep=t2),),
            keep_headers=True,
            use=None,
            actor="admin",
        )
    with pytest.raises(ApplicationInputError, match="listed twice"):
        await service.rotate(
            created.connection_id,
            key_slots=(KeySlot(keep=t1), KeySlot(replace=SecretStr(k1))),
            keep_headers=True,
            use=None,
            actor="admin",
        )
