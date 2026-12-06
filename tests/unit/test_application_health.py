# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Process-health state, readiness aggregation, and cache transitions."""

import asyncio

import pytest
from lightrag.exceptions import EmbeddingBaselineMismatchError

from dlightrag._compose import _workspace_build_failure
from dlightrag.application.health import ApplicationHealth, SeedFailure
from dlightrag.application.model_connections.registry import HeadState


async def test_readiness_is_single_flight_and_invalidated_by_state_transitions() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def probe() -> str | None:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return None

    health = ApplicationHealth(readiness_probe=probe, readiness_cache_seconds=60.0)
    assert await health.readiness_detail() == "RAG service is not ready"

    health.mark_ready()
    first = asyncio.create_task(health.readiness_detail())
    second = asyncio.create_task(health.readiness_detail())
    await started.wait()
    release.set()
    assert await asyncio.gather(first, second) == [None, None]
    assert calls == 1

    health.mark_component_degraded("corpus_storage")
    assert health.is_ready is True
    assert health.is_degraded is True
    assert health.warnings == ("Corpus storage unavailable",)
    assert await health.readiness_detail() is None
    assert calls == 1

    health.mark_not_ready()
    assert await health.readiness_detail() == "RAG service is not ready"
    health.mark_ready()
    assert await health.readiness_detail() is None
    assert calls == 2

    health.mark_closed()
    assert await health.readiness_detail() == "RAG service is not ready"


def test_health_owns_image_capability_summary() -> None:
    health = ApplicationHealth(readiness_probe=None)
    summary = {"status": "supported", "effective_max_images": 8}

    health.set_answer_image_capability(summary)

    assert health.answer_image_capability == summary


def test_health_defaults_image_capability_to_fail_closed_unknown() -> None:
    health = ApplicationHealth(readiness_probe=None)

    assert health.answer_image_capability == {
        "status": "unknown",
        "effective_max_images": 0,
        "configured_ceiling": 0,
        "model": None,
    }


def test_closing_preserves_degraded_diagnostics() -> None:
    health = ApplicationHealth(readiness_probe=None)
    health.mark_component_degraded("corpus_storage")

    health.mark_closed()
    health.mark_ready()
    health.mark_component_degraded("providers")

    assert health.is_closed is True
    assert health.is_ready is False
    assert health.is_degraded is True
    assert health.warnings == ("Corpus storage unavailable",)


def test_component_view_is_bounded_and_recovery_clears_stale_warning() -> None:
    health = ApplicationHealth(readiness_probe=None)
    health.mark_ready()
    health.mark_component_degraded("providers")

    assert health.components["providers"] == {
        "status": "degraded",
        "detail": "Model providers unavailable",
    }
    assert health.is_ready is True

    health.mark_component_healthy("providers")

    assert health.components["providers"] == {"status": "healthy"}
    assert "Model providers unavailable" not in health.warnings
    assert len(health.components) == 10


async def test_transition_discards_an_inflight_pre_transition_verdict() -> None:
    old_started = asyncio.Event()
    release_old = asyncio.Event()
    calls = 0

    async def probe() -> str | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            old_started.set()
            await release_old.wait()
            return None
        return "new failure"

    health = ApplicationHealth(readiness_probe=probe, readiness_cache_seconds=60.0)
    health.mark_ready()
    old_waiter = asyncio.create_task(health.readiness_detail())
    await old_started.wait()

    health.mark_ready()
    assert await health.readiness_detail() == "new failure"
    release_old.set()
    assert await old_waiter is None

    assert await health.readiness_detail() == "new failure"
    assert calls == 2


def models_of(health: ApplicationHealth, head: tuple[HeadState, str | None]) -> dict[str, object]:
    health.set_model_bindings_head(*head)
    return dict(health.models)


def test_models_report_the_head_the_registry_holds_and_why_a_seed_was_not_applied() -> None:
    health = ApplicationHealth(readiness_probe=None)
    assert health.models == {"state": "unconfigured"}
    ready = {"state": "ready", "revision": "sha256:abc"}
    assert models_of(health, ("ready", "sha256:abc")) == ready
    assert models_of(health, ("unreadable", "sha256:abc")) == {"state": "unreadable"}
    # A head that reads, whose Connection the key ring cannot open: the head's revision, no reason.
    assert models_of(health, ("sealed_unreadable", "sha256:abc")) == {
        "state": "sealed_unreadable",
        "revision": "sha256:abc",
    }

    health.set_model_seed_failures([SeedFailure("chat", "live_check")])
    assert models_of(health, ("unconfigured", None)) == {
        "state": "seed_failed",
        "failures": [{"where": "chat", "step": "live_check"}],
        "failure_count": 1,
    }
    # /health is open to anyone: at most ten places, and a count of all of them.
    health.set_model_seed_failures([SeedFailure("keys", "validation")] * 25)
    failed = models_of(health, ("unconfigured", None))
    assert len(failed["failures"]) == 10 and failed["failure_count"] == 25  # type: ignore[arg-type]
    # A head published since, by an administrator, makes the failed seed moot.
    assert models_of(health, ("ready", "sha256:abc")) == ready


def test_a_workspace_the_embedding_cannot_serve_fails_with_guidance_and_a_named_state() -> None:
    health = ApplicationHealth(readiness_probe=None)
    mismatch = EmbeddingBaselineMismatchError(
        workspace="sales",
        mismatches=[
            {
                "target": "chunks",
                "recorded_model": "old",
                "recorded_dim": 8,
                "expected_model": "new",
                "expected_dim": 8,
            }
        ],
    )

    failure = _workspace_build_failure(mismatch, workspace_id="sales", health=health)

    assert "dlightrag-rebuild-vdb" in str(failure)
    # With no head there is no embedding to differ; and a workspace is never named on /health.
    assert models_of(health, ("unconfigured", None)) == {"state": "unconfigured"}
    reported = models_of(health, ("ready", "sha256:abc"))
    assert reported["state"] == "embedding_mismatch" and "sales" not in str(reported)
    # It clears when the workspace builds; any other failure is the generic one and leaves it be.
    health.clear_embedding_mismatch("sales")
    other = _workspace_build_failure(ConnectionError("down"), workspace_id="sales", health=health)
    assert "dlightrag-rebuild-vdb" not in str(other)
    assert models_of(health, ("ready", "sha256:abc"))["state"] == "ready"


async def test_a_failed_workspace_build_keeps_the_errors_a_caller_maps_to_an_outcome() -> None:
    """A schema error and a revoked Connection reach the caller as they are, so that a Run that
    needs the workspace ends as ``model_connection_revoked``; anything else is named for the
    operator, with the dependency's own words kept in the cause."""
    from dlightrag._compose import _built_workspace
    from dlightrag.engine.ai.bindings import ConnectionRevokedError
    from dlightrag.engine.rag.workspace.ports import CorpusSchemaError

    health = ApplicationHealth(readiness_probe=None)

    async def failing(error: Exception) -> None:
        raise error

    for kept in (ConnectionRevokedError("revoked"), CorpusSchemaError("missing schema")):
        with pytest.raises(type(kept)) as raised:
            await _built_workspace(failing(kept), workspace_id="sales", health=health)  # type: ignore[arg-type]
        assert raised.value is kept

    with pytest.raises(RuntimeError, match="Dependency initialization failed") as wrapped:
        await _built_workspace(failing(ValueError("boom")), workspace_id="sales", health=health)  # type: ignore[arg-type]
    assert isinstance(wrapped.value.__cause__, ValueError)
