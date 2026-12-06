# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Applying a document of Connections and Model Bindings, and the command that does it (ADR 0127)."""

import io
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dlightrag.adapters import models_cli
from dlightrag.application.errors import ApplicationInputError
from dlightrag.application.model_connections.apply import (
    AppliedConnection,
    ApplyInterrupted,
    ApplyResult,
    ModelsApplier,
)
from dlightrag.application.model_connections.document import ModelsDocument
from dlightrag.application.model_connections.models import RotationFailure
from dlightrag.application.model_connections.publication import (
    ModelBindingsRevisionConflict,
    RejectedItem,
)
from dlightrag.application.model_connections.registry import ModelBindingsRegistry
from dlightrag.application.model_connections.secret import ConnectionSecret
from tests.support.model_connections import (
    Deployment,
    ProviderCalls,
    bindings_document,
    fake_providers,
    ring,
    secret,
)

ACTOR = "cli:models-apply"


class Unauthorized(Exception):
    status_code = 401


@pytest.fixture(autouse=True)
def providers(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    return fake_providers(monkeypatch)


def models_document(
    chat: str = "chat", voyage_url: str | None = None, *extra: Mapping[str, object]
) -> ModelsDocument:
    """The document a file states: Connections by name, and Bindings that call them by name."""
    connections = [{"name": "chat", "headers": ["Authorization"]}, {"name": "exa"}]
    return ModelsDocument.model_validate(
        {
            "connections": [*connections, {"name": "voyage", "base_url": voyage_url}, *extra],
            "bindings": bindings_document(chat=chat, voyage="voyage", exa="exa"),
        }
    )


def keys(**changes: ConnectionSecret) -> dict[str, ConnectionSecret]:
    return {
        "chat": secret("sk-chat", Authorization="Bearer gw"),
        "voyage": secret("sk-voyage"),
        "exa": secret("sk-exa-1", "sk-exa-2"),
        **changes,
    }


async def unconfigured() -> tuple[Deployment, ModelsApplier]:
    deployment = Deployment()
    await deployment.registry.start()
    applier = ModelsApplier(
        connections=deployment.service, registry=deployment.registry, bindings=deployment.admin
    )
    return deployment, applier


def actions(result: ApplyResult) -> dict[str, str]:
    return {applied.name: applied.action for applied in result.connections}


async def test_a_document_creates_its_connections_and_publishes_its_bindings_by_id() -> None:
    deployment, applier = await unconfigured()

    result = await applier.apply(models_document(), keys(), actor=ACTOR)

    assert actions(result) == {"chat": "created", "voyage": "created", "exa": "created"}
    assert result.published and not result.refused
    head = deployment.registry.head()
    assert head is not None and head.revision == result.revision
    views = {view.name: view.connection_id for view in await deployment.service.list_connections()}
    assert str(head.document.chat.default.connection) == views["chat"]
    assert str(head.document.embedding.connection) == views["voyage"]
    audited = deployment.connections_store.audit + deployment.bindings_store.audit
    assert {entry.actor for entry in audited} == {ACTOR}


async def test_applying_the_same_document_twice_changes_and_publishes_nothing(
    providers: ProviderCalls,
) -> None:
    deployment, applier = await unconfigured()
    first = await applier.apply(models_document(), keys(), actor=ACTOR)
    audited = len(deployment.connections_store.audit), len(deployment.bindings_store.audit)
    called = len(providers.chat), len(providers.embeddings), len(providers.web)

    second = await applier.apply(models_document(), keys(), actor=ACTOR)

    assert set(actions(second).values()) == {"unchanged"}
    assert not second.published and second.revision == first.revision
    assert (
        len(deployment.connections_store.audit),
        len(deployment.bindings_store.audit),
    ) == audited
    assert (len(providers.chat), len(providers.embeddings), len(providers.web)) == called


async def test_a_connection_whose_keys_differ_is_rotated_by_its_name() -> None:
    deployment, applier = await unconfigured()
    first = await applier.apply(models_document(), keys(), actor=ACTOR)

    second = await applier.apply(models_document(), keys(voyage=secret("sk-voyage-2")), actor=ACTOR)

    assert actions(second) == {"chat": "unchanged", "voyage": "rotated", "exa": "unchanged"}
    assert not second.published and second.revision == first.revision
    (voyage,) = [v for v in await deployment.service.list_connections() if v.name == "voyage"]
    assert (voyage.secret_version, voyage.key_tag) == (2, secret("sk-voyage-2").key_tag)


@pytest.mark.parametrize(
    ("document", "given", "where"),
    [
        (
            models_document("nope"),
            keys(),
            ["chat.default.connection", "chat.roles.extract.connection"],
        ),
        (models_document(), {k: v for k, v in keys().items() if k != "exa"}, ["connections[1]"]),
        (models_document(), keys(chat=secret("sk-chat")), ["connections[0]"]),
        (models_document(), keys(stray=secret("sk-stray")), ["keys.stray"]),
    ],
    ids=["unknown connection", "missing keys", "headers differ", "keys for no connection"],
)
async def test_a_document_that_disagrees_with_itself_or_its_keys_changes_nothing(
    document: ModelsDocument, given: dict[str, ConnectionSecret], where: list[str]
) -> None:
    deployment, applier = await unconfigured()

    result = await applier.apply(document, given, actor=ACTOR)

    assert [item.where for item in result.refused] == where
    assert result.connections == () and await deployment.service.list_connections() == ()
    assert deployment.registry.head_revision is None


async def test_a_connection_is_never_moved_to_another_endpoint_by_its_name() -> None:
    _, applier = await unconfigured()
    await applier.apply(models_document(), keys(), actor=ACTOR)

    result = await applier.apply(
        models_document(voyage_url="https://voyage.example.com"), keys(), actor=ACTOR
    )

    assert [item.where for item in result.refused] == ["connections[2]"]
    assert "endpoint" in result.refused[0].reason


async def test_an_endpoint_is_never_moved_even_where_the_key_ring_cannot_open_the_keys() -> None:
    deployment, applier = await unconfigured()
    first = models_document(voyage_url="https://8.8.8.8/v1")
    await applier.apply(first, keys(), actor=ACTOR)
    lost = ModelBindingsRegistry(
        bindings=deployment.bindings_store,
        connections=deployment.connections_store,
        cipher=ring("new", "new"),
    )
    blind = ModelsApplier(connections=deployment.service, registry=lost, bindings=deployment.admin)

    result = await blind.apply(
        models_document(voyage_url="https://1.1.1.1/v1"), keys(), actor=ACTOR
    )

    assert [item.where for item in result.refused] == ["connections[2]"]
    assert "endpoint" in result.refused[0].reason


async def test_nothing_is_rotated_while_a_connection_to_be_created_would_be_refused() -> None:
    deployment, applier = await unconfigured()
    await applier.apply(models_document(), keys(), actor=ACTOR)
    refused_endpoint = {"name": "extra", "base_url": "http://api.example.com/v1"}

    result = await applier.apply(
        models_document("chat", None, refused_endpoint),
        {**keys(voyage=secret("sk-voyage-2")), "extra": secret("sk-extra")},
        actor=ACTOR,
    )

    assert [item.where for item in result.refused] == ["connections[3]"]
    assert result.connections == ()
    views = {view.name: view for view in await deployment.service.list_connections()}
    assert views["voyage"].secret_version == 1 and "extra" not in views


async def test_a_name_is_kept_as_the_service_keeps_it_so_that_applying_again_finds_it() -> None:
    deployment, applier = await unconfigured()
    await applier.apply(models_document(), keys(), actor=ACTOR)
    padded = models_document().model_dump(mode="json")
    padded["connections"][0]["name"] = "  chat "

    again = await applier.apply(ModelsDocument.model_validate(padded), keys(), actor=ACTOR)

    assert set(actions(again).values()) == {"unchanged"} and not again.published
    assert len(await deployment.service.list_connections()) == 3
    padded["connections"][0]["name"] = "x" * 121
    with pytest.raises(ValueError, match="1 to 120 printable"):
        ModelsDocument.model_validate(padded)


async def test_a_write_that_fails_part_way_says_which_connections_were_written_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment, applier = await unconfigured()
    create = deployment.service.create

    async def create_unless_voyage(**kwargs: Any) -> Any:
        if kwargs["name"] == "voyage":
            raise ConnectionResetError("database at db.internal went away")
        return await create(**kwargs)

    monkeypatch.setattr(deployment.service, "create", create_unless_voyage)

    with pytest.raises(ApplyInterrupted) as stopped:
        await applier.apply(models_document(), keys(), actor=ACTOR)

    assert [applied.name for applied in stopped.value.applied] == ["chat", "exa"]
    assert "'voyage'" in str(stopped.value) and "ConnectionResetError" in str(stopped.value)
    assert "db.internal" not in str(stopped.value)  # only the kind of an error that is not ours


async def test_a_publication_that_must_find_no_head_is_refused_where_one_exists() -> None:
    deployment, applier = await unconfigured()
    first = await applier.apply(models_document(), keys(), actor=ACTOR)

    with pytest.raises(ModelBindingsRevisionConflict):
        await applier.apply(models_document(), keys(), actor=ACTOR, require_no_head=True)

    assert deployment.registry.head_revision == first.revision


async def test_a_publication_that_is_refused_leaves_its_connections_for_a_corrected_run(
    providers: ProviderCalls,
) -> None:
    deployment, applier = await unconfigured()
    providers.fail_with = Unauthorized()

    refused = await applier.apply(models_document(), keys(), actor=ACTOR)

    assert {item.step for item in refused.refused} == {"live_check"}
    assert set(actions(refused).values()) == {"created"}
    assert deployment.registry.head_revision is None

    providers.fail_with = None
    corrected = await applier.apply(
        models_document(), keys(voyage=secret("sk-voyage-fixed")), actor=ACTOR
    )

    assert actions(corrected) == {"chat": "unchanged", "voyage": "rotated", "exa": "unchanged"}
    assert corrected.published and len(await deployment.service.list_connections()) == 3


@pytest.mark.parametrize("refused", [False, True])
def test_the_command_takes_the_file_and_standard_input_prints_each_item_and_exits_on_refusal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    refused: bool,
) -> None:
    result = ApplyResult(
        (
            AppliedConnection("chat", "created"),
            AppliedConnection(
                "voyage",
                "rotated",
                (
                    RotationFailure("embedding", "unauthorized"),
                    RotationFailure("rerank", "timeout"),
                ),
            ),
        ),
        "sha256:abc",
        published=not refused,
        refused=(RejectedItem("embedding", "embedding", "Memory holds 8"),) if refused else (),
    )
    calls: list[tuple[str, str]] = []

    async def run_apply(config: object, *, document_text: str, keys_text: str) -> ApplyResult:
        calls.append((document_text, keys_text))
        return result

    document = tmp_path / "models.yaml"
    document.write_text("connections: []\n", encoding="utf-8")
    monkeypatch.setattr(models_cli, "run_apply", run_apply)
    monkeypatch.setattr(models_cli, "get_config", lambda: SimpleNamespace(is_reader=False))
    monkeypatch.setattr(models_cli, "set_config", lambda _config: None)
    monkeypatch.setattr("sys.stdin", io.StringIO('{"chat": "sk-secret"}'))

    if refused:
        with pytest.raises(SystemExit) as exit_info:
            models_cli.main(["apply", str(document)])
        assert exit_info.value.code == 1
    else:
        models_cli.main(["apply", str(document)])

    # The keys come from standard input, never the file, and are never echoed.
    assert calls == [("connections: []\n", '{"chat": "sk-secret"}')]
    out, err = capsys.readouterr()
    assert out.splitlines()[:2] == [
        "Connection chat: created",
        "Connection voyage: rotated (the new key was saved, but its check failed: "
        "embedding: unauthorized, rerank: timeout)",
    ]
    assert ("refused at embedding (embedding): Memory holds 8" in err) is refused
    assert "sk-secret" not in out + err


async def test_a_document_that_carries_keys_is_refused_before_anything_is_touched() -> None:
    text = "connections: []\nbindings: {}\nsecrets: {chat: sk-in-the-file}\n"

    with pytest.raises(ApplicationInputError) as refused:
        await models_cli.run_apply(
            SimpleNamespace(),  # type: ignore[arg-type]  # a refusal comes before config is read
            document_text=text,
            keys_text="{}",
        )

    assert "secrets" in str(refused.value) and "sk-in-the-file" not in str(refused.value)


def test_the_command_says_what_was_applied_before_a_write_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stopped = ApplyInterrupted(
        "exa",
        (AppliedConnection("chat", "created"), AppliedConnection("voyage", "rotated")),
        OSError(),
    )

    async def run_apply(config: object, *, document_text: str, keys_text: str) -> ApplyResult:
        raise stopped

    document = tmp_path / "models.yaml"
    document.write_text("connections: []\n", encoding="utf-8")
    monkeypatch.setattr(models_cli, "run_apply", run_apply)
    monkeypatch.setattr(models_cli, "get_config", lambda: SimpleNamespace(is_reader=False))
    monkeypatch.setattr(models_cli, "set_config", lambda _config: None)
    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))

    with pytest.raises(SystemExit) as exit_info:
        models_cli.main(["apply", str(document)])

    assert "Applying stopped at Connection 'exa'" in str(exit_info.value)
    assert capsys.readouterr().out.splitlines() == [
        "Connection chat: created",
        "Connection voyage: rotated",
    ]
