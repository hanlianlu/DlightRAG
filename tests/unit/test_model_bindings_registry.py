# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The registry: the head and any revision, and the keys a revision's uses open."""

import asyncio
import copy
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from dlightrag.application.errors import ApplicationNotFoundError, DependencyUnavailableError
from dlightrag.application.model_connections.bindings import ModelBindings
from dlightrag.application.model_connections.models import ConnectionAccess
from dlightrag.application.model_connections.registry import (
    ModelConnectionRevoked,
    ModelSecretsUnreadable,
)
from dlightrag.application.model_connections.secret import SealedSecret
from tests.support.model_connections import (
    Deployment,
    ProviderCalls,
    bindings_document,
    fake_providers,
    ring,
    secret,
)


@pytest.fixture(autouse=True)
def providers(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    return fake_providers(monkeypatch)


async def test_a_revision_resolves_each_use_into_the_settings_the_engine_takes() -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    await deployment.publish_directly(document)

    resolved = await deployment.registry.at(document.revision)

    default = resolved.chat("default")
    assert (default.api_key, dict(default.request_headers)) == (
        "sk-chat-1",
        {"Authorization": "Bearer gw"},
    )
    # The account the call goes through is named for the step that records it; no key is.
    assert default.connection_id == deployment.ids["chat"]
    assert resolved.chat("keyword") == default
    assert resolved.chat("extract").structured_output == "json_object"
    assert resolved.embedding().api_key == "sk-voyage"
    assert resolved.rerank().api_key == "sk-voyage"
    assert resolved.rerank_scorer() is None
    exa = resolved.web_search()[0]
    assert (exa.adapter, exa.account().keys) == ("exa", ("sk-exa-1", "sk-exa-2"))
    # The account is named for the cooling that follows it, and its first key by a short tag only.
    assert exa.account().connection_id == deployment.ids["exa"]
    assert exa.account().key_tag == secret("sk-exa-1").key_tag
    assert [item.adapter for item in resolved.web_extract()] == ["exa", "browser"]


async def test_the_head_follows_publications_and_a_revision_is_read_once() -> None:
    deployment = await Deployment().start()
    assert deployment.registry.head() is None
    document = deployment.document()

    await deployment.publish_directly(document)

    head = deployment.registry.head()
    assert head is not None and head.revision == document.revision
    assert await deployment.registry.at(document.revision) is head
    with pytest.raises(ApplicationNotFoundError):
        await deployment.registry.at("sha256:" + "0" * 64)


async def test_a_rotated_key_reaches_the_next_call_once_the_process_hears_of_it() -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    await deployment.publish_directly(document)
    resolved = await deployment.registry.at(document.revision)
    assert resolved.embedding().api_key == "sk-voyage"

    await deployment.service.rotate(
        deployment.ids["voyage"], secret=secret("sk-voyage-new"), use=None, actor="admin"
    )
    assert deployment.connections_store.listener is not None
    await deployment.connections_store.listener()

    # The revision a Run pinned is the same one; only its key moved, and with no wait.
    assert resolved.embedding().api_key == "sk-voyage-new"
    assert resolved is await deployment.registry.at(document.revision)


async def test_a_key_read_while_its_connection_changes_is_read_again_and_never_kept_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = await Deployment().start()
    chat = deployment.ids["chat"]
    read = deployment.connections_store.access
    reading, release = asyncio.Event(), asyncio.Event()
    reads = 0

    async def slow(connection_ids: Sequence[str]) -> Mapping[str, ConnectionAccess]:
        nonlocal reads
        reads += 1
        found = await read(connection_ids)
        if reads == 1:
            reading.set()
            await release.wait()
        return found

    monkeypatch.setattr(deployment.connections_store, "access", slow)
    opening = asyncio.create_task(deployment.registry.open_connection(chat))
    await reading.wait()

    # The first read has the old keys in hand when the change is heard.
    await deployment.service.rotate(chat, secret=secret("sk-chat-new"), use=None, actor="admin")
    assert deployment.connections_store.listener is not None
    await deployment.connections_store.listener()
    release.set()

    assert (await opening).secret.keys[0].get_secret_value() == "sk-chat-new"
    assert (await deployment.registry.open_connection(chat)).secret.keys[0].get_secret_value() == (
        "sk-chat-new"
    )


async def test_a_revoked_connection_fails_its_own_uses_and_no_other() -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    await deployment.publish_directly(document)
    resolved = await deployment.registry.at(document.revision)
    resolved.chat("default")

    await deployment.service.revoke(deployment.ids["chat"], actor="admin")
    assert deployment.connections_store.listener is not None
    await deployment.connections_store.listener()

    with pytest.raises(ModelConnectionRevoked, match="model_connection_revoked"):
        resolved.chat("default")
    assert resolved.embedding().model == "embed-model"


async def test_a_key_ring_that_cannot_open_the_keys_is_an_outage_not_a_revocation() -> None:
    deployment = await Deployment(cipher=ring("new", "new")).start()
    document = deployment.document()
    await deployment.publish_directly(document)

    with pytest.raises(ModelSecretsUnreadable) as outage:
        (await deployment.registry.at(document.revision)).chat("default")

    assert isinstance(outage.value, DependencyUnavailableError)
    assert not isinstance(outage.value, ModelConnectionRevoked)


async def test_the_places_the_head_calls_a_connection_from_are_what_its_rotation_names() -> None:
    deployment = await Deployment().start()
    await deployment.publish_directly(deployment.document())

    uses = deployment.registry.uses_of(deployment.ids["exa"])

    assert [(use.where, use.use.kind) for use in uses] == [
        ("web.search[0]", "web"),
        ("web.extract[0]", "web"),
    ]
    assert deployment.registry.uses_of("00000000-0000-4000-8000-000000000000") == ()


async def test_a_head_this_release_cannot_read_is_reported_and_is_published_over() -> None:
    deployment = await Deployment().start()
    unreadable = "sha256:" + "b" * 64
    deployment.bindings_store.head = unreadable
    deployment.bindings_store.unreadable.add(unreadable)
    assert deployment.bindings_store.listener is not None
    await deployment.bindings_store.listener()

    assert (deployment.registry.head_state, deployment.registry.head_revision) == (
        "unreadable",
        unreadable,
    )
    assert deployment.registry.head() is None
    shown = await deployment.admin.head()
    assert (shown.revision, shown.document) == (unreadable, None)

    published = await deployment.admin.publish(
        deployment.document(), expected_revision=unreadable, actor="admin"
    )

    assert deployment.registry.head_state == "ready" and published.revision != unreadable


def _other_document(deployment: Deployment) -> ModelBindings:
    raw = bindings_document(
        chat=deployment.ids["chat"], voyage=deployment.ids["voyage"], exa=deployment.ids["exa"]
    )
    raw["chat"]["default"]["model"] = "other-chat-model"
    return ModelBindings.model_validate(raw)


async def test_a_pinned_revision_resolves_on_its_own_model_after_the_head_moves_on() -> None:
    deployment = await Deployment().start()
    first, second = deployment.document(), _other_document(deployment)
    await deployment.publish_directly(first)
    pinned = await deployment.registry.at(first.revision)

    await deployment.publish_directly(second)

    assert pinned.chat("default").model == "chat-model"
    head = deployment.registry.head()
    assert head is not None and head.chat("default").model == "other-chat-model"


async def test_the_head_hook_runs_after_the_head_moved_and_one_failing_subscriber_stops_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    deployment = await Deployment().start()
    heard: list[tuple[str, str | None]] = []

    async def failing() -> None:
        raise RuntimeError("a subscriber that breaks")

    async def hearing() -> None:
        heard.append((deployment.registry.head_state, deployment.registry.head_revision))

    deployment.registry.on_head_change(failing)
    deployment.registry.on_head_change(hearing)
    document = deployment.document()

    with caplog.at_level(logging.WARNING):
        await deployment.publish_directly(document)
        # A wake that finds the head where it was announces nothing.
        assert deployment.bindings_store.listener is not None
        await deployment.bindings_store.listener()

    assert heard == [("ready", document.revision)]
    assert deployment.registry.head_revision == document.revision
    assert "head subscriber failed" in caplog.text


async def _heard(deployment: Deployment) -> None:
    """The process hears of a change to a Connection, and reads its Connections again."""
    assert deployment.connections_store.listener is not None
    await deployment.connections_store.listener()


async def test_a_connection_that_cannot_be_read_does_not_hold_back_the_others(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    await deployment.publish_directly(document)
    resolved = await deployment.registry.at(document.revision)
    chat, voyage, exa = (deployment.ids[name] for name in ("chat", "voyage", "exa"))
    read = deployment.connections_store.access
    statements: list[tuple[str, ...]] = []
    unreadable: set[str] = set()

    async def one_row_goes_missing(connection_ids: Sequence[str]) -> Mapping[str, ConnectionAccess]:
        statements.append(tuple(connection_ids))
        found = await read(connection_ids)
        return {key: row for key, row in found.items() if key not in unreadable}

    monkeypatch.setattr(deployment.connections_store, "access", one_row_goes_missing)
    unreadable.add(exa)
    await deployment.service.rotate(chat, secret=secret("sk-chat-new"), use=None, actor="admin")
    await deployment.service.revoke(voyage, actor="admin")
    statements.clear()

    with caplog.at_level(logging.WARNING), pytest.raises(ExceptionGroup) as failed:
        await _heard(deployment)

    # One statement read all three, and the one that failed was named, with its class and no key.
    assert statements == [(chat, voyage, exa)]
    assert [type(error) for error in failed.value.exceptions] == [ApplicationNotFoundError]
    assert f"Model Connection {exa} could not be read again (ApplicationNotFoundError)" in (
        caplog.text
    )
    assert "sk-" not in caplog.text
    # The rotation and the revocation of the others landed; the failed one answers as it did.
    assert resolved.chat("default").api_key == "sk-chat-new"
    with pytest.raises(ModelConnectionRevoked):
        resolved.embedding()
    assert [item.account().keys for item in resolved.web_search()] == [("sk-exa-1", "sk-exa-2")]

    unreadable.clear()
    await deployment.service.rotate(exa, secret=secret("sk-exa-new"), use=None, actor="admin")
    await _heard(deployment)

    assert [item.account().keys for item in resolved.web_search()] == [("sk-exa-new",)]


async def test_a_web_chain_opens_each_position_when_the_chain_reaches_it_and_not_before() -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    await deployment.publish_directly(document)
    resolved = await deployment.registry.at(document.revision)
    await deployment.service.revoke(deployment.ids["exa"], actor="admin")
    await _heard(deployment)

    # The chain is asked for, and nothing is opened: a revoked account fails its own position.
    search, extract = resolved.web_search(), resolved.web_extract()

    assert [item.adapter for item in search] == ["exa"]
    assert [item.adapter for item in extract] == ["exa", "browser"]
    with pytest.raises(ModelConnectionRevoked):
        search[0].account()
    # A use of another Connection is not touched by it.
    assert resolved.chat("default").api_key == "sk-chat-1"


def _spoiled(deployment: Deployment, connection_id: str) -> SealedSecret:
    """Replace a Connection's envelope with one no ring opens; the original is returned."""
    originals = deployment.connections_store.secrets
    original = originals[connection_id]
    originals[connection_id] = SealedSecret(original.key_id, "not-an-envelope")
    return original


async def test_keys_the_ring_could_not_open_are_opened_at_the_next_call_for_the_revision() -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    await deployment.publish_directly(document)
    resolved = await deployment.registry.at(document.revision)
    chat = deployment.ids["chat"]
    original = _spoiled(deployment, chat)
    await _heard(deployment)
    with pytest.raises(ModelSecretsUnreadable):
        resolved.chat("default")

    # The ring is repaired, and the wake that would have said so is lost.
    deployment.connections_store.secrets[chat] = original
    with pytest.raises(ModelSecretsUnreadable):
        resolved.chat("default")
    assert await deployment.registry.at(document.revision) is resolved

    assert resolved.chat("default").api_key == "sk-chat-1"


async def test_a_refresh_that_read_unreadable_does_not_overwrite_what_a_call_read_after_it_began(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    await deployment.publish_directly(document)
    resolved = await deployment.registry.at(document.revision)
    chat = deployment.ids["chat"]
    original = _spoiled(deployment, chat)
    await _heard(deployment)
    read = deployment.connections_store.access
    reading, release = asyncio.Event(), asyncio.Event()
    waited = False

    async def first_read_waits(connection_ids: Sequence[str]) -> Mapping[str, ConnectionAccess]:
        nonlocal waited
        found = await read(connection_ids)
        if not waited:
            waited = True
            reading.set()
            await release.wait()
        return found

    monkeypatch.setattr(deployment.connections_store, "access", first_read_waits)
    refreshing = asyncio.create_task(_heard(deployment))
    await reading.wait()
    # The refresh holds the spoiled envelope in hand when the ring is repaired and a call opens it.
    deployment.connections_store.secrets[chat] = original
    opened = await deployment.registry.open_connection(chat)
    release.set()
    await refreshing

    assert resolved.chat("default").api_key == "sk-chat-1"
    assert (await deployment.registry.open_connection(chat)) is opened


@pytest.mark.parametrize("keyless", ["revoked", "unreadable"])
async def test_options_are_read_without_a_key_so_a_connection_with_none_still_has_them(
    keyless: str,
) -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    await deployment.publish_directly(document)
    resolved = await deployment.registry.at(document.revision)
    chat = deployment.ids["chat"]
    if keyless == "revoked":
        await deployment.service.revoke(chat, actor="admin")
    else:
        _spoiled(deployment, chat)
    await _heard(deployment)

    with pytest.raises(ModelConnectionRevoked if keyless == "revoked" else ModelSecretsUnreadable):
        resolved.chat("extract")
    options = resolved.options("extract")

    assert (options.model, options.api_key, options.connection_id) == ("chat-model", None, chat)
    assert options.structured_output == "json_object" and not options.request_headers
    assert resolved.embedding().api_key == "sk-voyage"


async def test_the_head_is_sealed_unreadable_while_the_ring_cannot_open_a_connection_it_names() -> (
    None
):
    deployment = await Deployment().start()
    heard: list[str] = []

    async def hearing() -> None:
        heard.append(deployment.registry.head_state)

    deployment.registry.on_head_change(hearing)
    await deployment.publish_directly(deployment.document())
    chat = deployment.ids["chat"]
    original = _spoiled(deployment, chat)
    await _heard(deployment)
    assert deployment.registry.head_state == "sealed_unreadable"

    # A resynchronization that finds nothing new says nothing; the repair is heard once it is read.
    await _heard(deployment)
    deployment.connections_store.secrets[chat] = original
    await _heard(deployment)
    assert deployment.registry.head_state == "ready"
    # A revoked Connection is an administrator's act and not an outage of the ring.
    await deployment.service.revoke(deployment.ids["voyage"], actor="admin")
    await _heard(deployment)

    assert heard == ["ready", "sealed_unreadable", "ready"]


@pytest.mark.parametrize(
    ("default_options", "scorer", "temperature", "model_kwargs"),
    [
        pytest.param({}, "inherit", None, {}, id="inherit-leaves-sampling-unset"),
        pytest.param(
            {"temperature": 0.3, "model_kwargs": {"top_p": 0.9}},
            "inherit",
            0.3,
            {"top_p": 0.9},
            id="inherit-takes-the-defaults-own",
        ),
        pytest.param({}, {"model": "scorer-model"}, None, {}, id="explicit-leaves-sampling-unset"),
        pytest.param(
            {},
            {"model": "scorer-model", "temperature": 0.0, "model_kwargs": {"seed": 7}},
            0.0,
            {"seed": 7},
            id="explicit-sets-its-own",
        ),
    ],
)
async def test_the_chat_reranker_scores_with_the_sampling_its_own_assignment_states(
    default_options: dict[str, Any],
    scorer: Any,
    temperature: float | None,
    model_kwargs: dict[str, Any],
) -> None:
    deployment = await Deployment().start()
    document = copy.deepcopy(
        bindings_document(
            chat=deployment.ids["chat"], voyage=deployment.ids["voyage"], exa=deployment.ids["exa"]
        )
    )
    document["chat"]["default"].update(default_options)
    if isinstance(scorer, dict):
        scorer = {
            "connection": deployment.ids["chat"],
            "provider": "openai",
            "api_family": "chat_completion",
            **scorer,
        }
    document["rerank"] = {"enabled": True, "strategy": "chat_llm_reranker", "scorer": scorer}
    published = ModelBindings.model_validate(document)
    await deployment.publish_directly(published)

    scoring = (await deployment.registry.at(published.revision)).rerank_scorer()

    # No temperature is ever invented for it: unset stays unset, and a request carries none.
    assert scoring is not None
    assert scoring.temperature == temperature
    assert scoring.model_kwargs_copy() == model_kwargs
    assert scoring.api_key == "sk-chat-1"
    assert scoring.model == ("chat-model" if scorer == "inherit" else "scorer-model")
