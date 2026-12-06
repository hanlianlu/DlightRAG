# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""``dlightrag-models status``: where a deployment's models are, with no key (ADR 0127)."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dlightrag.adapters import models_cli
from dlightrag.application.model_connections.seed import SEED_FILE
from tests.support.model_connections import (
    Deployment,
    ProviderCalls,
    bindings_document,
    fake_providers,
    seed_text,
)

SECRETS = ("sk-chat", "sk-voyage", "sk-exa-1", "sk-exa-2", "Bearer gateway")
#: What the fixture's Bindings say for each role, however they are stored.
ROLES = {
    "default": "openai · chat-model",
    "extract": "openai · chat-model",
    "keyword": "inherit",
    "query": "inherit",
    "vlm": "inherit",
    "embedding": "voyage · embed-model (dim 8)",
    "rerank": "voyage_reranker",
    "web search": "exa",
    "web extract": "exa, browser",
}


@pytest.fixture(autouse=True)
def providers(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    return fake_providers(monkeypatch)


class Pool:
    """The command's connection pool: it is bound to the configuration and closed after."""

    def __init__(self) -> None:
        self.bound: object = None
        self.closed = False

    def bind(self, config: object) -> None:
        self.bound = config

    async def close(self) -> None:
        self.closed = True


class Down:
    """A database that does not answer."""

    async def initialize(self, *, validate_only: bool) -> None:
        raise ConnectionRefusedError("db.internal:5432")

    async def aclose(self) -> None:
        pass


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> Pool:
    pool = Pool()
    monkeypatch.setattr(models_cli, "pg_pool", pool)
    return pool


def serve(monkeypatch: pytest.MonkeyPatch, store: object) -> None:
    """The command opens this store in place of the PostgreSQL one."""
    monkeypatch.setattr(models_cli, "PGModelBindingsStore", lambda: store)


def config(directory: Path) -> Any:
    return SimpleNamespace(working_dir_path=directory)


def write_seed(directory: Path, text: str | None = None) -> None:
    (directory / SEED_FILE).write_text(text or seed_text(), encoding="utf-8")


def test_summarize_bindings_says_provider_and_model_of_each_role_and_no_endpoint() -> None:
    roles = models_cli.summarize_bindings(bindings_document(chat="c", voyage="v", exa="e"))

    assert roles == ROLES


def test_summarize_bindings_says_off_for_a_disabled_reranker_and_empty_chains() -> None:
    document = bindings_document(chat="c", voyage="v", exa="e")
    document |= {"rerank": {"enabled": False}, "web": {"search": [], "extract": []}}

    roles = models_cli.summarize_bindings(document)

    assert (roles["rerank"], roles["web search"], roles["web extract"]) == ("off", "off", "off")


async def test_a_published_head_lists_its_roles_and_no_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pool: Pool
) -> None:
    deployment = await Deployment().start()
    await deployment.publish_directly(deployment.document())
    serve(monkeypatch, deployment.bindings_store)

    status = await models_cli.run_status(config(tmp_path))

    assert status == {
        "state": "head",
        "revision": deployment.bindings_store.head,
        "roles": ROLES,
        "seed_pending": False,
    }
    assert pool.bound == config(tmp_path) and pool.closed
    assert not any(secret in json.dumps(status) for secret in SECRETS)


async def test_a_waiting_seed_lists_the_roles_of_the_file_and_never_its_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pool: Pool
) -> None:
    write_seed(tmp_path)
    serve(monkeypatch, Deployment().bindings_store)

    status = await models_cli.run_status(config(tmp_path))

    assert status == {"state": "seed", "revision": None, "roles": ROLES, "seed_pending": True}
    assert not any(secret in json.dumps(status) for secret in SECRETS)


async def test_a_seed_is_reported_even_where_the_database_does_not_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pool: Pool
) -> None:
    write_seed(tmp_path)
    serve(monkeypatch, Down())

    status = await models_cli.run_status(config(tmp_path))

    assert (status["state"], status["roles"]) == ("seed", ROLES)
    assert pool.closed


async def test_neither_a_head_nor_a_seed_is_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pool: Pool
) -> None:
    serve(monkeypatch, Deployment().bindings_store)

    status = await models_cli.run_status(config(tmp_path))

    assert status == {"state": "none", "revision": None, "roles": None, "seed_pending": False}


async def test_a_database_that_does_not_answer_and_no_seed_is_unknown_because_a_head_may_exist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pool: Pool
) -> None:
    serve(monkeypatch, Down())

    status = await models_cli.run_status(config(tmp_path))

    assert status == {"state": "unknown", "revision": None, "roles": None, "seed_pending": False}
    assert pool.closed


async def test_a_head_wins_over_a_seed_that_still_waits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pool: Pool
) -> None:
    seed = json.loads(seed_text())
    seed["bindings"]["chat"]["default"]["model"] = "seed-model"
    write_seed(tmp_path, json.dumps(seed))
    deployment = await Deployment().start()
    await deployment.publish_directly(deployment.document())
    serve(monkeypatch, deployment.bindings_store)

    status = await models_cli.run_status(config(tmp_path))

    assert status["state"] == "head" and status["seed_pending"] is True
    assert status["roles"]["default"] == "openai · chat-model"


async def test_a_head_this_release_cannot_read_is_still_a_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pool: Pool
) -> None:
    deployment = await Deployment().start()
    await deployment.publish_directly(deployment.document())
    deployment.bindings_store.unreadable.add(str(deployment.bindings_store.head))
    serve(monkeypatch, deployment.bindings_store)

    status = await models_cli.run_status(config(tmp_path))

    assert (status["state"], status["roles"]) == ("head", None)


@pytest.mark.parametrize("text", ["not: [valid", "- a list\n", "connections: []\n"])
async def test_a_seed_that_cannot_be_read_is_not_pending(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pool: Pool, text: str
) -> None:
    write_seed(tmp_path, text)
    serve(monkeypatch, Deployment().bindings_store)

    status = await models_cli.run_status(config(tmp_path))

    assert (status["state"], status["seed_pending"]) == ("none", False)


def test_the_status_command_prints_json_and_works_on_a_read_only_replica(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {"state": "head", "revision": "sha256:abc", "roles": {"default": "openai · gpt"}}

    async def run_status(config: object) -> dict[str, Any]:
        return answer

    monkeypatch.setattr(models_cli, "run_status", run_status)
    monkeypatch.setattr(models_cli, "get_config", lambda: SimpleNamespace(is_reader=True))
    monkeypatch.setattr(models_cli, "set_config", lambda _config: None)

    models_cli.main(["status"])

    assert json.loads(capsys.readouterr().out) == answer
