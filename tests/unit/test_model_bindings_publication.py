# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Publishing and restoring Model Bindings: each step, the refusals, and what is left behind."""

import asyncio
from typing import Any

import pytest

from dlightrag.application.errors import ApplicationNotFoundError
from dlightrag.application.model_connections.audit import PublicationChecks
from dlightrag.application.model_connections.bindings import ModelBindings
from dlightrag.application.model_connections.bindings_store import PublishedBindings
from dlightrag.application.model_connections.publication import (
    ModelBindingsReadOnlyError,
    ModelBindingsRejected,
    ModelBindingsRevisionConflict,
    ModelBindingsRevisionInUseError,
)
from dlightrag.engine.ai.catalog import (
    ModelCatalogue,
    catalogue_overlay_revision,
    parse_catalogue_entry,
)
from tests.support.model_connections import (
    NOW,
    Deployment,
    ProviderCalls,
    bindings_document,
    fake_providers,
    secret,
)

UNKNOWN = "00000000-0000-4000-8000-000000000000"


class Unauthorized(Exception):
    status_code = 401


@pytest.fixture(autouse=True)
def providers(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    return fake_providers(monkeypatch)


def catalogue_entry(*, off: str | None) -> dict[str, Any]:
    levels = {"off": off, "minimal": None, "low": "low", "medium": None}
    levels |= {"high": "high", "xhigh": None, "max": None}
    return {
        "provider": "openai",
        "model": "chat-model",
        "base_url": None,
        "profile": {
            "context_window_tokens": 100_000,
            "max_input_tokens": None,
            "max_output_tokens": 10_000,
            "supports_images": False,
            "reasoning": {"format": "openrouter", "levels": levels},
        },
    }


def reasoning_off(document: Any) -> Any:
    """The same bindings with the default chat model asking for its reasoning to be off."""
    stated = document.model_dump(mode="json")
    stated["chat"]["default"]["reasoning"] = "off"
    return type(document).model_validate(stated)


def edited(document: Any, **default_options: Any) -> Any:
    stated = document.model_dump(mode="json")
    stated["chat"]["default"].update(default_options)
    return type(document).model_validate(stated)


async def test_the_first_publication_makes_one_real_call_per_wire_and_creates_the_head(
    providers: ProviderCalls,
) -> None:
    deployment = await Deployment().start()
    document = deployment.document()

    view = await deployment.admin.publish(document, expected_revision=None, actor="admin")

    head = deployment.registry.head()
    assert head is not None and view.revision == document.revision == head.revision
    # The default and the extract role differ in their wire, and every key of a Web pool answers.
    assert (len(providers.chat), len(providers.embeddings), len(providers.reranks)) == (2, 1, 1)
    assert len(providers.web) == 2
    (entry,) = deployment.bindings_store.audit
    assert (entry.action, entry.from_revision, entry.to_revision, entry.actor) == (
        "publish",
        None,
        document.revision,
        "admin",
    )
    assert entry.checks == PublicationChecks(called=5, reused=0)
    assert {
        row.last_check.outcome
        for row in deployment.connections_store.rows.values()
        if row.last_check
    } == {"ok"}


async def test_a_later_publication_calls_only_the_wires_the_head_does_not_already_make(
    providers: ProviderCalls,
) -> None:
    deployment = await Deployment().start()
    first = deployment.document()
    await deployment.admin.publish(first, expected_revision=None, actor="admin")
    calls = len(providers.chat)
    changed = edited(first, temperature=0.5)
    stated = changed.model_dump(mode="json")
    stated["chat"]["roles"]["extract"]["model"] = "another-model"
    changed = type(first).model_validate(stated)

    await deployment.admin.publish(changed, expected_revision=first.revision, actor="admin")

    assert len(providers.chat) == calls + 1
    assert deployment.bindings_store.audit[-1].checks == PublicationChecks(called=1, reused=4)


async def test_a_publication_that_names_what_cannot_serve_it_is_refused_before_any_call(
    providers: ProviderCalls,
) -> None:
    deployment = await Deployment().start()
    stated = deployment.document().model_dump(mode="json")
    stated["chat"]["roles"]["extract"]["connection"] = UNKNOWN
    stated["embedding"]["connection"] = deployment.ids["exa"]
    document = type(deployment.document()).model_validate(stated)

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.publish(document, expected_revision=None, actor="admin")

    assert [(item.where, item.step) for item in refused.value.items] == [
        ("chat.roles.extract", "validation"),
        ("embedding", "validation"),
    ]
    assert "exactly one key" in refused.value.items[1].reason
    assert providers.chat == [] and deployment.bindings_store.head is None


async def test_a_chain_that_names_the_agent_browser_is_refused_where_the_deployment_has_none(
    providers: ProviderCalls,
) -> None:
    deployment = await Deployment(browser_enabled=False).start()
    document = deployment.document()  # its Extract chain names the browser after Exa

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.publish(document, expected_revision=None, actor="admin")

    assert [(item.where, item.step) for item in refused.value.items] == [
        ("web.extract[1]", "validation")
    ]
    assert "Agent Browser is not enabled" in refused.value.items[0].reason
    assert providers.chat == [] and deployment.bindings_store.head is None

    # The same chain without the browser publishes, and with the browser it does where one is enabled.
    stated = document.model_dump(mode="json")
    stated["web"]["extract"] = stated["web"]["extract"][:1]
    without = type(document).model_validate(stated)
    await deployment.admin.publish(without, expected_revision=None, actor="admin")
    enabled = await Deployment().start()
    await enabled.admin.publish(enabled.document(), expected_revision=None, actor="admin")


async def test_a_catalogue_that_cannot_serve_a_reasoning_level_refuses_before_any_call(
    providers: ProviderCalls,
) -> None:
    entry = parse_catalogue_entry(catalogue_entry(off=None))
    catalogue = ModelCatalogue(
        builtin_revision=catalogue_overlay_revision((entry,)), builtin_entries=(entry,)
    )
    deployment = await Deployment(catalogue=catalogue).start()

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.publish(
            reasoning_off(deployment.document()), expected_revision=None, actor="admin"
        )

    assert [(item.where, item.step) for item in refused.value.items] == [
        ("chat.default", "catalogue")
    ]
    assert providers.chat == [] and deployment.bindings_store.head is None


async def test_the_catalogue_is_judged_again_as_committed_inside_the_publication() -> None:
    deployment = await Deployment().start()
    # This process's catalogue serves the level; the one committed meanwhile does not.
    deployment.bindings_store.overlay = [parse_catalogue_entry(catalogue_entry(off=None)).as_dict()]

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.publish(
            reasoning_off(deployment.document()), expected_revision=None, actor="admin"
        )

    assert refused.value.items[0].step == "catalogue"
    assert deployment.bindings_store.head is None and deployment.bindings_store.audit == []


async def test_a_call_that_fails_refuses_the_publication_and_is_recorded_on_its_connection(
    providers: ProviderCalls,
) -> None:
    deployment = await Deployment().start()
    providers.fail_with = Unauthorized("nope")

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.publish(deployment.document(), expected_revision=None, actor="admin")

    assert {(item.step, item.reason) for item in refused.value.items} == {
        ("live_check", "unauthorized")
    }
    assert {item.where for item in refused.value.items} >= {"chat.default", "embedding", "rerank"}
    chat = deployment.connections_store.rows[deployment.ids["chat"]]
    assert chat.last_check is not None and chat.last_check.outcome == "failed"
    assert deployment.bindings_store.head is None


async def test_a_check_that_times_out_is_one_outcome_among_those_recorded_for_the_others(
    providers: ProviderCalls,
) -> None:
    deployment = await Deployment(check_timeout=0.05).start()
    providers.web_gate = asyncio.Barrier(3)  # a Web call never answers

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.publish(deployment.document(), expected_revision=None, actor="admin")

    assert {(item.where, item.reason) for item in refused.value.items} == {
        ("web.search[0]", "timeout"),
        ("web.extract[0]", "timeout"),
    }
    last = {
        name: deployment.connections_store.rows[connection_id].last_check
        for name, connection_id in deployment.ids.items()
    }
    assert [(name, check.error_class if check else None) for name, check in last.items()] == [
        ("chat", None),
        ("voyage", None),
        ("exa", "timeout"),
    ]
    assert last["chat"] is not None and last["chat"].outcome == "ok"
    assert last["voyage"] is not None and last["voyage"].outcome == "ok"


@pytest.mark.parametrize(("end", "state"), [("retire", "retired"), ("revoke", "revoked")])
async def test_a_revision_whose_connection_has_since_ended_is_not_restored(
    end: str, state: str
) -> None:
    deployment = await Deployment().start()
    spare = (
        await deployment.service.create(
            name="spare", base_url=None, secret=secret("sk-spare"), actor="admin"
        )
    ).connection_id
    stated = deployment.document().model_dump(mode="json")
    stated["chat"]["roles"]["extract"]["connection"] = spare
    first = type(deployment.document()).model_validate(stated)
    second = deployment.document()
    await deployment.admin.publish(first, expected_revision=None, actor="admin")
    await deployment.admin.publish(second, expected_revision=first.revision, actor="admin")
    await getattr(deployment.service, end)(spare, actor="admin")
    assert deployment.connections_store.listener is not None
    await deployment.connections_store.listener()  # the NOTIFY every process hears

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.restore(
            first.revision, expected_revision=second.revision, actor="admin"
        )

    assert [(item.where, item.step, item.reason) for item in refused.value.items] == [
        ("chat.roles.extract", "validation", f"this Connection is {state}")
    ]
    assert deployment.bindings_store.head == second.revision


async def test_a_revision_whose_connection_is_gone_is_refused_place_by_place() -> None:
    deployment = await Deployment().start()
    first = deployment.document()
    await deployment.admin.publish(first, expected_revision=None, actor="admin")
    gone = ModelBindings.model_validate(
        bindings_document(chat=UNKNOWN, voyage=deployment.ids["voyage"], exa=UNKNOWN)
    )
    deployment.bindings_store.published[gone.revision] = PublishedBindings(
        gone.revision, gone, first.revision, NOW, "admin"
    )

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.restore(
            gone.revision, expected_revision=first.revision, actor="admin"
        )

    assert {(item.where, item.step, item.reason) for item in refused.value.items} == {
        (where, "validation", "this Connection does not exist")
        for where in ("chat.default", "chat.roles.extract", "web.search[0]", "web.extract[0]")
    }
    assert deployment.bindings_store.head == first.revision
    # A revision that was never published is still not found, which is a different answer.
    with pytest.raises(ApplicationNotFoundError):
        await deployment.admin.restore("sha256:" + "0" * 64, expected_revision=None, actor="admin")


async def test_a_connection_that_ends_while_the_checks_run_is_refused_inside_the_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = await Deployment().start()
    checked = deployment.admin._live_checks  # noqa: SLF001 - the one moment between steps 4 and the commit

    async def retire_meanwhile(*args: Any, **kwargs: Any) -> Any:
        result = await checked(*args, **kwargs)
        await deployment.service.retire(deployment.ids["exa"], actor="other-admin")
        return result

    monkeypatch.setattr(deployment.admin, "_live_checks", retire_meanwhile)

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.publish(deployment.document(), expected_revision=None, actor="admin")

    assert {(item.where, item.reason) for item in refused.value.items} == {
        ("web.search[0]", "this Connection is retired"),
        ("web.extract[0]", "this Connection is retired"),
    }
    assert deployment.bindings_store.head is None


async def test_a_writer_who_read_an_older_head_is_told_where_it_is_now(
    providers: ProviderCalls,
) -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    await deployment.admin.publish(document, expected_revision=None, actor="admin")
    calls = len(providers.chat)

    with pytest.raises(ModelBindingsRevisionConflict) as stale:
        await deployment.admin.publish(
            edited(document, temperature=0.2), expected_revision=None, actor="admin"
        )

    assert stale.value.current_revision == document.revision
    assert stale.value.error_kind == "bindings_revision_conflict"
    assert len(providers.chat) == calls


async def test_publishing_what_the_head_already_is_changes_nothing_and_says_so(
    providers: ProviderCalls,
) -> None:
    deployment = await Deployment().start()
    document = deployment.document()
    first = await deployment.admin.publish(document, expected_revision=None, actor="admin")
    calls, audited = len(providers.chat), len(deployment.bindings_store.audit)

    again = await deployment.admin.publish(
        document, expected_revision=document.revision, actor="admin"
    )
    restored = await deployment.admin.restore(
        document.revision, expected_revision=document.revision, actor="admin"
    )

    assert first.published is True
    assert [view.published for view in (again, restored)] == [False, False]
    assert [view.revision for view in (again, restored)] == [document.revision] * 2
    assert len(deployment.bindings_store.published) == 1
    assert (len(providers.chat), len(deployment.bindings_store.audit)) == (calls, audited)


async def test_a_publication_that_loses_the_compare_and_set_names_the_head_that_won(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = await Deployment().start()
    store = deployment.bindings_store

    async def lost(**_: Any) -> bool:
        store.head = "sha256:" + "9" * 64
        return False

    monkeypatch.setattr(store, "publish", lost)

    with pytest.raises(ModelBindingsRevisionConflict) as conflict:
        await deployment.admin.publish(deployment.document(), expected_revision=None, actor="admin")

    assert conflict.value.current_revision == "sha256:" + "9" * 64


async def test_a_restore_publishes_an_old_revision_again_and_leaves_it_as_it_was_written() -> None:
    deployment = await Deployment().start()
    first = deployment.document()
    await deployment.admin.publish(first, expected_revision=None, actor="first-admin")
    second = edited(first, temperature=0.5)
    await deployment.admin.publish(second, expected_revision=first.revision, actor="admin")

    view = await deployment.admin.restore(
        first.revision, expected_revision=second.revision, actor="restorer"
    )

    assert view.revision == first.revision
    assert deployment.bindings_store.published[first.revision].published_by == "first-admin"
    entry = deployment.bindings_store.audit[-1]
    assert (entry.action, entry.actor, entry.from_revision, entry.to_revision) == (
        "restore",
        "restorer",
        second.revision,
        first.revision,
    )


async def test_a_replica_that_may_only_read_publishes_nothing() -> None:
    deployment = await Deployment(read_only=True).start()

    with pytest.raises(ModelBindingsReadOnlyError):
        await deployment.admin.publish(deployment.document(), expected_revision=None, actor="admin")

    assert (await deployment.admin.head()).revision is None
    assert deployment.bindings_store.published == {}


async def test_the_history_page_reads_a_revision_from_storage_and_opens_no_key() -> None:
    deployment = await Deployment().start()
    # An old revision names a Connection that is not there (nor any longer reachable).
    old = ModelBindings.model_validate(
        bindings_document(chat=UNKNOWN, voyage=deployment.ids["voyage"], exa=deployment.ids["exa"])
    )
    stored = PublishedBindings(old.revision, old, None, NOW, "admin")
    deployment.bindings_store.published[old.revision] = stored

    assert await deployment.admin.revision(old.revision) == stored
    with pytest.raises(ApplicationNotFoundError):
        await deployment.admin.revision("sha256:" + "0" * 64)


async def test_delete_revision_removes_unused_evicts_cache_and_refuses_head_or_pinned_run() -> None:
    deployment = await Deployment().start()
    first = deployment.document()
    await deployment.admin.publish(first, expected_revision=None, actor="admin")
    second = edited(first, temperature=0.5)
    await deployment.admin.publish(second, expected_revision=first.revision, actor="admin")
    # Warm the process cache with the older revision to confirm eviction on delete.
    await deployment.registry.at(first.revision)
    assert first.revision in deployment.registry._revisions  # noqa: SLF001

    # Active head cannot be deleted.
    with pytest.raises(ModelBindingsRevisionInUseError) as head_err:
        await deployment.admin.delete_revision(second.revision, actor="admin")
    assert head_err.value.reason == "active_head"

    # A revision pinned by an in-flight Run cannot be deleted.
    deployment.bindings_store.pinned_revisions.add(first.revision)
    with pytest.raises(ModelBindingsRevisionInUseError) as run_err:
        await deployment.admin.delete_revision(first.revision, actor="admin")
    assert run_err.value.reason == "pinned_by_run"
    assert first.revision in deployment.bindings_store.published

    # Once unpinned, deletion removes the row, records an audit entry, and evicts the cache.
    deployment.bindings_store.pinned_revisions.clear()
    deleted = await deployment.admin.delete_revision(first.revision, actor="cleaner")
    assert deleted == first.revision
    assert first.revision not in deployment.bindings_store.published
    assert first.revision not in deployment.registry._revisions  # noqa: SLF001
    entry = deployment.bindings_store.audit[-1]
    assert (entry.action, entry.actor, entry.from_revision, entry.to_revision) == (
        "delete",
        "cleaner",
        first.revision,
        second.revision,
    )

    with pytest.raises(ApplicationNotFoundError):
        await deployment.admin.delete_revision(first.revision, actor="cleaner")


async def test_prune_revisions_removes_only_unused_and_reports_pinned_revisions() -> None:
    deployment = await Deployment().start()
    first = deployment.document()
    await deployment.admin.publish(first, expected_revision=None, actor="admin")
    second = edited(first, temperature=0.4)
    await deployment.admin.publish(second, expected_revision=first.revision, actor="admin")
    third = edited(first, temperature=0.8)
    await deployment.admin.publish(third, expected_revision=second.revision, actor="admin")
    deployment.bindings_store.pinned_revisions.add(second.revision)

    result = await deployment.admin.prune_revisions(actor="cleaner")

    assert result.deleted == (first.revision,)
    assert result.kept_in_use == 1
    assert set(deployment.bindings_store.published) == {second.revision, third.revision}
    entry = deployment.bindings_store.audit[-1]
    assert (entry.action, entry.actor, entry.from_revision, entry.to_revision) == (
        "prune",
        "cleaner",
        first.revision,
        third.revision,
    )


async def test_a_read_only_replica_refuses_delete_and_prune() -> None:
    deployment = await Deployment(read_only=True).start()
    with pytest.raises(ModelBindingsReadOnlyError):
        await deployment.admin.delete_revision("sha256:" + "0" * 64, actor="admin")
    with pytest.raises(ModelBindingsReadOnlyError):
        await deployment.admin.prune_revisions(actor="admin")
