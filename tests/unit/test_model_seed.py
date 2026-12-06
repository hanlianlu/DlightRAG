# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The first-start seed: applied once, deleted once it commits, and never a key in what it says."""

import logging
from pathlib import Path

import pytest

from dlightrag.application.health import SeedFailure
from dlightrag.application.model_connections.apply import ModelsApplier
from dlightrag.application.model_connections.bindings import ModelBindings
from dlightrag.application.model_connections.seed import SEED_FILE, ModelSeed
from tests.support.model_connections import (
    Deployment,
    ProviderCalls,
    bindings_document,
    fake_providers,
    seed_text,
)


class Unauthorized(Exception):
    status_code = 401


@pytest.fixture(autouse=True)
def providers(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    return fake_providers(monkeypatch)


def seed_of(deployment: Deployment, path: Path, *, read_only: bool = False) -> ModelSeed:
    applier = ModelsApplier(
        connections=deployment.service, registry=deployment.registry, bindings=deployment.admin
    )
    return ModelSeed(
        path=path,
        store=deployment.bindings_store,
        registry=deployment.registry,
        applier=applier,
        read_only=read_only,
    )


async def writer(**options: object) -> Deployment:
    deployment = Deployment(**options)  # type: ignore[arg-type]
    await deployment.registry.start()
    return deployment


@pytest.fixture
def seed_file(tmp_path: Path) -> Path:
    path = tmp_path / SEED_FILE
    path.write_text(seed_text(), encoding="utf-8")
    path.chmod(0o600)
    return path


async def test_a_seed_is_applied_through_the_publication_path_and_deleted_once_it_commits(
    seed_file: Path,
) -> None:
    deployment = await writer()

    assert await seed_of(deployment, seed_file).apply() == ()

    assert not seed_file.exists() and deployment.registry.head_state == "ready"
    (published,) = deployment.bindings_store.audit
    assert (published.action, published.actor) == ("publish", "seed")
    assert len(await deployment.service.list_connections()) == 3


async def test_a_seed_that_finds_a_head_is_deleted_with_one_warning_and_applies_nothing(
    seed_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    deployment = await Deployment().start()
    await deployment.admin.publish(deployment.document(), expected_revision=None, actor="admin")
    caplog.set_level(logging.WARNING)

    assert await seed_of(deployment, seed_file).apply() == ()

    assert not seed_file.exists()
    (warning,) = [r.getMessage() for r in caplog.records if SEED_FILE in r.getMessage()]
    assert "already published" in warning
    assert len(await deployment.service.list_connections()) == 3  # the three it started with


async def test_a_seed_that_fails_its_check_stays_says_why_without_a_key_and_is_retried_corrected(
    seed_file: Path, providers: ProviderCalls, caplog: pytest.LogCaptureFixture
) -> None:
    deployment = await writer()
    providers.fail_with = Unauthorized()
    caplog.set_level(logging.INFO)

    failures = await seed_of(deployment, seed_file).apply()

    assert seed_file.exists() and deployment.registry.head_revision is None
    # Health gets where and at which step; the log has why.
    assert {(failure.where, failure.step) for failure in failures} == {
        (section, "live_check") for section in ("chat", "embedding", "rerank", "web")
    }
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "chat.default: unauthorized" in logged
    spoken = f"{failures!r}\n{logged}"
    assert "sk-" not in spoken and "gateway" not in spoken

    providers.fail_with = None
    seed_file.write_text(seed_text(voyage="sk-voyage-fixed"), encoding="utf-8")
    assert await seed_of(deployment, seed_file).apply() == ()
    assert not seed_file.exists() and deployment.registry.head_state == "ready"
    # The Connections the failed start created are those the corrected seed found by name.
    assert len(await deployment.service.list_connections()) == 3


async def test_a_seed_that_is_not_yaml_stays_and_names_its_line_and_none_of_its_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    path = tmp_path / SEED_FILE
    path.write_text("connections: []\nsecrets: {chat: sk-secret: [\n", encoding="utf-8")

    failures = await seed_of(await writer(), path).apply()

    assert failures == (SeedFailure("seed", "parse"),) and path.exists()
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "line" in logged and "sk-secret" not in logged


async def test_a_reader_leaves_the_seed_to_a_writer(seed_file: Path) -> None:
    deployment = await writer(read_only=True)

    assert await seed_of(deployment, seed_file, read_only=True).apply() == ()

    assert seed_file.exists() and deployment.registry.head_revision is None


@pytest.mark.parametrize(
    "error", [PermissionError("/secret/path"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")]
)
async def test_a_seed_that_cannot_be_read_is_a_failure_that_names_only_the_kind_of_error(
    seed_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    def unreadable(self: Path, *args: object, **kwargs: object) -> str:
        raise error

    monkeypatch.setattr(Path, "read_text", unreadable)
    caplog.set_level(logging.WARNING)

    failures = await seed_of(await writer(), seed_file).apply()

    assert failures == (SeedFailure("seed", "read"),) and seed_file.exists()
    (warning,) = [r.getMessage() for r in caplog.records]
    assert (
        f"could not be read ({type(error).__name__})" in warning and "/secret/path" not in warning
    )


async def test_a_seed_another_writer_already_applied_says_nothing(
    seed_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    deployment = await Deployment().start()
    await deployment.admin.publish(deployment.document(), expected_revision=None, actor="seed")
    real = deployment.bindings_store.exclusive_seed

    async def after_the_other_writer(apply):  # type: ignore[no-untyped-def]
        seed_file.unlink()  # it held the lock first, applied the file and deleted it
        return await real(apply)

    monkeypatch.setattr(deployment.bindings_store, "exclusive_seed", after_the_other_writer)
    caplog.set_level(logging.WARNING)

    assert await seed_of(deployment, seed_file).apply() == ()
    assert not [r for r in caplog.records if SEED_FILE in r.getMessage()]


async def test_a_head_published_after_the_seeds_check_is_never_replaced(
    seed_file: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    deployment = await Deployment().start()
    stated = bindings_document(**{name: deployment.ids[name] for name in ("chat", "voyage", "exa")})
    stated["chat"]["default"]["model"] = "the-administrators-model"
    theirs = ModelBindings.model_validate(stated)
    real_reload, reloads = deployment.registry.reload_head, 0

    async def reload_head() -> None:
        nonlocal reloads
        reloads += 1
        if reloads == 2:  # the seed saw no head; the administrator publishes before it publishes
            await deployment.admin.publish(theirs, expected_revision=None, actor="admin")
        await real_reload()

    monkeypatch.setattr(deployment.registry, "reload_head", reload_head)
    caplog.set_level(logging.WARNING)

    assert await seed_of(deployment, seed_file).apply() == ()

    assert deployment.registry.head_revision == theirs.revision
    assert [entry.actor for entry in deployment.bindings_store.audit] == ["admin"]
    assert not seed_file.exists()  # it is moot, and it is not reported as a failure
    assert any("published meanwhile" in r.getMessage() for r in caplog.records)
