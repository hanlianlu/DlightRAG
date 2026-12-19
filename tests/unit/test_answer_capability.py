# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Unit tests for answer-model image capability derivation."""

import asyncio
import base64
import dataclasses
import io
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from dlightrag.application.answer.capabilities import (
    AnswerCapabilities,
    AnswerCapabilityCoordinator,
    AnswerCapabilityView,
)
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.application.answer.image_capability import (
    AnswerImageCapability,
    derive_effective_max_images,
)
from dlightrag.application.answer.resources.resolver import AnswerResourceResolver
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.settings.projections import (
    answer_capability_settings,
    answer_resource_settings,
)
from dlightrag.engine.agent.session.fold import PriorTurns, WorkingContextProjection
from dlightrag.engine.ai import vision
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.catalog import model_profile_for
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import (
    CHAT_MODEL_SELECTORS,
    ModelSettings,
)
from dlightrag.engine.ai.vision import (
    ImageCapabilityStatus,
    ImageProbeOutcome,
    ModelImageCapabilities,
)
from dlightrag.engine.evidence.ledger import EvidenceLedger
from tests.support.config_helpers import mutate_config
from tests.support.evidence import add_rows
from tests.support.model_connections import StaticBindings


@pytest.mark.parametrize(
    ("status", "configured_ceiling", "expected"),
    [
        pytest.param("unsupported", 0, 0, id="unsupported_zero_ceiling_forces_zero"),
        pytest.param("supported", 6, 6, id="supported_uses_configured_ceiling"),
        pytest.param("unknown", 6, 0, id="unknown_is_zero"),
        pytest.param("unsupported", 6, 0, id="unsupported_is_zero"),
    ],
)
def test_derive_effective_max_images(
    status: ImageCapabilityStatus, configured_ceiling: int, expected: int
) -> None:
    assert derive_effective_max_images(status, configured_ceiling) == expected


def test_capability_snapshot_is_frozen() -> None:
    cap = AnswerImageCapability(
        status="supported",
        configured_ceiling=6,
        effective_max_images=6,
        provider="openai",
        base_url=None,
        model="gpt-5.4",
        failure_kind=None,
    )
    assert cap.effective_max_images == 6

    with pytest.raises(dataclasses.FrozenInstanceError):
        cap.effective_max_images = 0  # type: ignore[misc]


def _coordinator(
    config: DlightragConfig,
    *,
    bindings: StaticBindings | None = None,
    image_capabilities: ModelImageCapabilities | None = None,
    profile_for: Any | None = None,
) -> tuple[AnswerCapabilityCoordinator, list[dict[str, object]], StaticBindings]:
    """The coordinator, what it told health, and the one revision these tests ask about."""
    health_updates: list[dict[str, object]] = []
    coordinator = AnswerCapabilityCoordinator(
        settings=answer_capability_settings(config),
        image_capabilities=image_capabilities
        or ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1)),
        on_answer_capability=health_updates.append,
        **({"profile_for": profile_for} if profile_for is not None else {}),
    )
    return coordinator, health_updates, bindings or StaticBindings()


def _stub_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    *statuses: ImageCapabilityStatus,
) -> tuple[ModelImageCapabilities, AsyncMock]:
    capabilities = ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1))
    resolve = AsyncMock(side_effect=[ImageProbeOutcome(status=status) for status in statuses])
    monkeypatch.setattr(capabilities, "resolve", resolve)
    return capabilities, resolve


def test_public_capability_snapshot_is_frozen() -> None:
    coordinator, _health_updates, bindings = _coordinator(_config())
    snapshot = coordinator.snapshot(bindings)

    assert isinstance(snapshot, AnswerCapabilities)
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.vlm_status = "supported"  # type: ignore[misc]


async def test_catalogue_invalidation_during_answer_probe_cannot_recache_old_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    profile = ModelProfile(context_window_tokens=100_000, supports_images=True)
    profiles = {role: profile for role in ("extract", "query", "vlm")}
    image_capabilities = ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1))

    async def resolve(_settings: ModelSettings) -> ImageProbeOutcome:
        started.set()
        await release.wait()
        return ImageProbeOutcome(status="supported")

    resolve_mock = AsyncMock(side_effect=resolve)
    monkeypatch.setattr(image_capabilities, "resolve", resolve_mock)
    coordinator, _updates, bindings = _coordinator(
        _config(),
        image_capabilities=image_capabilities,
        profile_for=lambda _settings: profiles["query"],
    )

    pending = asyncio.create_task(coordinator.probe_answer(bindings))
    await started.wait()
    profiles["query"] = dataclasses.replace(profile, supports_images=False)
    coordinator.invalidate_model_catalogue()
    release.set()
    await pending

    answer = coordinator.snapshot(bindings).answer
    assert answer is not None
    assert answer.status == "unsupported"
    assert answer.failure_kind == "profile_declared_unsupported"
    resolve_mock.assert_awaited_once()


async def test_capability_probe_targets_resolved_query_role_without_borrowing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    coordinator, health_updates, bindings = _coordinator(
        config,
        bindings=StaticBindings(
            ModelSettings(model="default-model", api_key="default-key"),
            query=ModelSettings(
                model="local-query",
                api_key=None,
                base_url="http://host.docker.internal:8888/v1",
            ),
        ),
    )
    probed: dict[str, object] = {}

    async def fake_probe(provider, *, model, model_kwargs=None):
        probed["model"] = model
        return ImageProbeOutcome(status="supported")

    def fake_get_provider(*_args, **kwargs):
        probed["api_key"] = kwargs["api_key"]
        return _Provider()

    monkeypatch.setattr("dlightrag.engine.ai.providers.get_provider", fake_get_provider)
    monkeypatch.setattr("dlightrag.engine.ai.vision.probe_image_capability", fake_probe)

    coordinator.follow_head(bindings)
    await coordinator.probe_answer(bindings)

    cap = coordinator.snapshot(bindings).answer
    ceiling = int(config.answer.generation.max_images)
    query_cfg = bindings.chat("query")
    assert isinstance(cap, AnswerImageCapability)
    assert cap.status == "supported"
    assert cap.effective_max_images == ceiling
    assert probed["model"] == query_cfg.model
    assert probed["api_key"] is None
    assert health_updates[-1]["status"] == "supported"


async def test_image_probe_runs_on_the_configured_wire_and_keys_its_cache_on_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Response-family model is probed over the Response wire, not Chat Completions."""
    families: list[str] = []

    def fake_get_provider(*_args, **kwargs):
        families.append(kwargs["api_family"])
        return _Provider()

    async def fake_probe(provider, *, model, model_kwargs=None):
        return ImageProbeOutcome(status="supported")

    monkeypatch.setattr("dlightrag.engine.ai.providers.get_provider", fake_get_provider)
    monkeypatch.setattr("dlightrag.engine.ai.vision.probe_image_capability", fake_probe)
    capabilities = ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1))

    await capabilities.resolve(ModelSettings(model="shared", api_family="response"))
    await capabilities.resolve(ModelSettings(model="shared", api_family="response"))
    await capabilities.resolve(ModelSettings(model="shared", api_family="chat_completion"))

    # Same model on another wire is another capability fact; the same wire is cached.
    assert families == ["response", "chat_completion"]


def _config() -> DlightragConfig:
    return DlightragConfig()  # pyright: ignore[reportCallIssue, reportArgumentType]


async def test_unknown_capability_lazily_reprobes_to_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_capabilities, resolve = _stub_capabilities(
        monkeypatch,
        "unknown",
        "supported",
    )
    coordinator, _health_updates, bindings = _coordinator(
        _config(), image_capabilities=image_capabilities
    )
    view = AnswerCapabilityView(coordinator)

    await coordinator.probe_answer(bindings)
    snapshot = await view.read(bindings)

    cap = snapshot.answer
    assert resolve.await_count == 2
    assert cap is not None and cap.status == "supported"
    assert cap.effective_max_images == _config().answer.generation.max_images


async def test_confirmed_image_context_refreshes_the_query_profile_after_reprobe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_capabilities, _resolve = _stub_capabilities(
        monkeypatch,
        "unknown",
        "supported",
    )
    coordinator, _health_updates, bindings = _coordinator(
        _config(), image_capabilities=image_capabilities
    )
    await coordinator.probe_answer(bindings)
    before = coordinator.request_model_context(bindings, None)

    after, capability = await coordinator.confirmed_live_answer_context(bindings, before)

    assert before.query.supports_images is False
    assert after.query.supports_images is True
    assert capability is not None and capability.status == "supported"


async def test_reprobe_updates_the_image_budget_a_run_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_capabilities, _resolve = _stub_capabilities(
        monkeypatch,
        "unknown",
        "supported",
    )
    coordinator, _health_updates, bindings = _coordinator(
        _config(), image_capabilities=image_capabilities
    )
    await coordinator.probe_answer(bindings)
    old_profile = coordinator.model_profile(bindings, "query")

    async def images_sent(profile: ModelProfile) -> int:
        """The picture blocks of the request a Run holding a visual passage sends, composed by the
        assembler with the image budget the capability gives that profile."""
        buffer = io.BytesIO()
        Image.new("RGB", (2, 2), "white").save(buffer, format="PNG")
        ledger = EvidenceLedger(image_budget=coordinator.answer_image_policy(profile).new_budget())
        add_rows(
            ledger,
            [
                {
                    "chunk_id": "visual-1",
                    "file_path": "chart.png",
                    "content": "chart",
                    "image_data": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }
            ],
        )
        await ledger.aflush_images()
        composed = await ContextAssembler(
            model_profile=profile,
            query="question",
            history=PriorTurns(),
            query_images=None,
            resource_manifest=(),
        ).control_turn(evidence=ledger, working=WorkingContextProjection())
        messages = composed.messages
        return sum(
            block.get("type") == "image_url"
            for message in messages
            if isinstance(message["content"], list)
            for block in message["content"]
        )

    before = await images_sent(old_profile)
    await coordinator.refresh_answer(bindings)
    after = await images_sent(coordinator.model_profile(bindings, "query"))

    assert before == 0
    assert after == 1


@pytest.mark.parametrize(
    "status",
    [
        pytest.param("supported", id="supported_is_terminal_no_reprobe"),
        pytest.param("unsupported", id="unsupported_is_terminal_no_reprobe"),
    ],
)
async def test_terminal_status_is_terminal_no_reprobe(
    monkeypatch: pytest.MonkeyPatch,
    status: ImageCapabilityStatus,
) -> None:
    image_capabilities, resolve = _stub_capabilities(
        monkeypatch,
        status,
        "unknown" if status == "supported" else "supported",
    )
    coordinator, _health_updates, bindings = _coordinator(
        _config(), image_capabilities=image_capabilities
    )
    await coordinator.probe_answer(bindings)
    await coordinator.refresh_answer(bindings)

    cap = coordinator.snapshot(bindings).answer
    assert resolve.await_count == 1
    assert cap is not None and cap.status == status


async def test_reprobe_respects_cooldown_when_still_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The cooldown lives in the shared probe cache, so a capability re-probe only
    # reaches a model call when that model's own cooldown has elapsed.
    probed = _probed_models(monkeypatch, "unknown")
    coordinator, _health_updates, bindings = _coordinator(_config())

    await coordinator.probe_answer(bindings)
    await coordinator.refresh_answer(bindings)

    assert len(probed) == 1


# --- Role-specific capability resolved from each role's own model config ------


class _Provider:
    """A provider the image probe is handed; the probe itself is the test's."""

    async def aclose(self) -> None:
        return None


def _install_probe(monkeypatch: pytest.MonkeyPatch, probe: Any) -> None:
    monkeypatch.setattr("dlightrag.engine.ai.providers.get_provider", lambda *_a, **_k: _Provider())
    monkeypatch.setattr("dlightrag.engine.ai.vision.probe_image_capability", probe)


def _probed_models(monkeypatch: pytest.MonkeyPatch, *statuses: ImageCapabilityStatus) -> list[str]:
    """Record every probed model, replying with *statuses* in order (last repeats)."""
    probed: list[str] = []
    replies = list(statuses) or ["supported"]

    async def fake_probe(_provider, *, model, model_kwargs=None):
        probed.append(model)
        return ImageProbeOutcome(status=replies[min(len(probed) - 1, len(replies) - 1)])

    _install_probe(monkeypatch, fake_probe)
    return probed


async def test_identical_resolved_configurations_share_one_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed = _probed_models(monkeypatch, "supported")
    capabilities = ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1))
    first = ModelSettings(
        provider="openai", model="shared", api_key="k", base_url="https://api.example/v1"
    )
    second = ModelSettings(
        provider="openai", model="shared", api_key="k", base_url="https://api.example/v1"
    )

    assert (await capabilities.resolve(first)).status == "supported"
    assert (await capabilities.resolve(second)).status == "supported"
    assert probed == ["shared"]


async def test_distinct_resolved_configurations_are_probed_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed = _probed_models(monkeypatch, "supported", "unsupported")
    capabilities = ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1))

    answer = await capabilities.resolve(
        ModelSettings(provider="openai", model="answer-model", api_key="k")
    )
    vlm = await capabilities.resolve(
        ModelSettings(provider="openai", model="vlm-model", api_key="k")
    )

    assert probed == ["answer-model", "vlm-model"]
    assert (answer.status, vlm.status) == ("supported", "unsupported")


async def test_distinct_capability_probes_share_scheduler_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = ModelScheduler(max_concurrency=1)
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    calls = 0

    async def probe(_provider, *, model, model_kwargs=None):
        nonlocal calls
        del model, model_kwargs
        calls += 1
        if calls == 1:
            first_started.set()
            await release_first.wait()
        return ImageProbeOutcome(status="supported")

    _install_probe(monkeypatch, probe)
    capabilities = ModelImageCapabilities(scheduler=scheduler)
    first = asyncio.create_task(
        capabilities.resolve(ModelSettings(provider="openai", model="first", api_key="k"))
    )
    await first_started.wait()
    second = asyncio.create_task(
        capabilities.resolve(ModelSettings(provider="openai", model="second", api_key="k"))
    )
    await asyncio.sleep(0)
    assert calls == 1

    release_first.set()
    assert [outcome.status for outcome in await asyncio.gather(first, second)] == [
        "supported",
        "supported",
    ]
    assert calls == 2


async def test_clear_during_inflight_probe_discards_the_stale_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    calls = 0

    async def probe(_provider, *, model, model_kwargs=None):
        nonlocal calls
        del model, model_kwargs
        calls += 1
        if calls == 1:
            first_started.set()
            await release_first.wait()
            return ImageProbeOutcome(status="supported")
        return ImageProbeOutcome(status="unsupported")

    _install_probe(monkeypatch, probe)
    capabilities = ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1))
    settings = ModelSettings(provider="openai", model="changed", api_key="k")

    pending = asyncio.create_task(capabilities.resolve(settings))
    await first_started.wait()
    capabilities.clear()
    release_first.set()

    assert (await pending).status == "unsupported"
    assert calls == 2
    assert (await capabilities.resolve(settings)).status == "unsupported"
    assert calls == 2


async def test_same_endpoint_with_a_different_key_is_not_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed = _probed_models(monkeypatch, "supported")
    capabilities = ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1))

    await capabilities.resolve(ModelSettings(provider="openai", model="m", api_key="key-one"))
    await capabilities.resolve(ModelSettings(provider="openai", model="m", api_key="key-two"))

    assert probed == ["m", "m"]


async def test_only_unknown_reprobes_and_only_once_per_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed = _probed_models(monkeypatch, "unknown")
    capabilities = ModelImageCapabilities(
        scheduler=ModelScheduler(max_concurrency=1),
        reprobe_cooldown_seconds=3600.0,
    )
    unknown = ModelSettings(provider="openai", model="flaky", api_key="k")
    terminal = ModelSettings(provider="openai", model="steady", api_key="k")

    await capabilities.resolve(unknown)
    await capabilities.resolve(unknown)  # inside the cooldown -> no second probe
    assert probed == ["flaky"]

    monkeypatch.setattr(capabilities, "_cooldown_seconds", 0.0)
    await capabilities.resolve(unknown)
    assert probed == ["flaky", "flaky"]

    probed = _probed_models(monkeypatch, "supported")
    await capabilities.resolve(terminal)
    await capabilities.resolve(terminal)
    assert probed == ["steady"]


async def test_a_slow_probe_does_not_spend_its_own_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreachable model must not be re-probed the moment its timeout returns."""
    now = [1_000.0]
    monkeypatch.setattr(vision, "time", SimpleNamespace(monotonic=lambda: now[0]))
    probed: list[str] = []

    async def slow_probe(_provider, *, model, model_kwargs=None):
        probed.append(model)
        now[0] += 60.0  # the probe alone outlasts the cooldown
        return ImageProbeOutcome(status="unknown", failure_kind="TimeoutError")

    _install_probe(monkeypatch, slow_probe)
    capabilities = ModelImageCapabilities(
        scheduler=ModelScheduler(max_concurrency=1),
        reprobe_cooldown_seconds=30.0,
    )
    cfg = ModelSettings(provider="openai", model="unreachable", api_key="k")

    await capabilities.resolve(cfg)
    await capabilities.resolve(cfg)

    assert probed == ["unreachable"]


async def test_concurrent_resolution_of_one_configuration_probes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    probed = _probed_models(monkeypatch, "supported")
    capabilities = ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1))
    cfg = ModelSettings(provider="openai", model="single-flight", api_key="k")

    await asyncio.gather(*(capabilities.resolve(cfg) for _ in range(4)))

    assert probed == ["single-flight"]


async def test_cancelled_probe_finishes_provider_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    close_started = asyncio.Event()
    release_close = asyncio.Event()

    class Provider:
        async def aclose(self) -> None:
            close_started.set()
            await release_close.wait()

    async def cancelled_probe(*_args, **_kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr("dlightrag.engine.ai.providers.get_provider", lambda *_a, **_k: Provider())
    monkeypatch.setattr("dlightrag.engine.ai.vision.probe_image_capability", cancelled_probe)
    capabilities = ModelImageCapabilities(scheduler=ModelScheduler(max_concurrency=1))
    task = asyncio.create_task(
        capabilities.resolve(ModelSettings(provider="openai", model="cancelled", api_key="k"))
    )
    await close_started.wait()
    release_close.set()

    with pytest.raises(asyncio.CancelledError):
        await task


async def test_resource_composition_never_constructs_a_visual_model() -> None:
    config = _config()
    capabilities, _, bindings = _coordinator(config)
    models = MagicMock()
    resolver = AnswerResourceResolver(
        settings=answer_resource_settings(config), models=models, capabilities=capabilities
    )
    registry = resolver.build_resource_context([])
    assert registry is not None
    models.vlm_func.assert_not_called()
    await registry.aclose()


async def test_zero_configured_ceiling_disables_answer_images_without_a_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probed = _probed_models(monkeypatch, "supported")
    config = _config()
    mutate_config(config, "answer.generation.max_images", 0)
    coordinator, _health_updates, bindings = _coordinator(config)

    await coordinator.probe_answer(bindings)
    capability = coordinator.snapshot(bindings).answer

    assert probed == []
    assert capability is not None
    assert capability.status == "unsupported"
    assert capability.failure_kind == "config_disabled"
    assert capability.effective_max_images == 0


async def test_live_probe_cannot_widen_profile_declared_image_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_capabilities, resolve = _stub_capabilities(monkeypatch, "supported")
    coordinator, _health_updates, bindings = _coordinator(
        _config(),
        bindings=StaticBindings(
            query=ModelSettings(
                provider="openai",
                model="declared-text-only",
                base_url="https://example.invalid/v1",
                api_key=None,
            )
        ),
        image_capabilities=image_capabilities,
        profile_for=lambda settings: (
            ModelProfile(
                context_window_tokens=1_048_576,
                max_output_tokens=262_144,
                supports_images=False,
            )
            if settings.model == "declared-text-only"
            else model_profile_for(settings)
        ),
    )

    await coordinator.probe_answer(bindings)

    capability = coordinator.snapshot(bindings).answer
    assert capability is not None
    assert capability.status == "unsupported"
    assert capability.failure_kind == "profile_declared_unsupported"
    assert coordinator.model_profile(bindings, "query").supports_images is False
    resolve.assert_not_awaited()


async def test_zero_configured_ceiling_settles_the_vlm_role_without_a_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No role has an image slot under a zero ceiling, so the probe buys nothing."""
    probed = _probed_models(monkeypatch, "supported")
    config = _config()
    mutate_config(config, "answer.generation.max_images", 0)
    coordinator, _health_updates, bindings = _coordinator(config)

    await coordinator.probe_vlm(bindings)

    assert probed == []
    assert coordinator.snapshot(bindings).vlm_status == "unsupported"


async def test_rerank_capability_is_probed_once_per_revision_from_its_scoring_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.engine.ai.settings import RerankSettings

    image_capabilities, resolve = _stub_capabilities(monkeypatch, "unsupported", "supported")
    coordinator, _health_updates, _roles = _coordinator(
        _config(), image_capabilities=image_capabilities
    )
    chat = RerankSettings(enabled=True, strategy="chat_llm_reranker")

    def scoring(revision: str, model: str) -> StaticBindings:
        return StaticBindings(revision=revision).with_uses(
            rerank=chat, scorer=ModelSettings(model=model, api_key="key")
        )

    first, second = scoring("sha256:one", "scorer-one"), scoring("sha256:two", "scorer-two")
    hosted = StaticBindings(revision="sha256:three").with_uses(
        rerank=RerankSettings(strategy="voyage_reranker", model="rerank-3")
    )

    assert await coordinator.rerank_vision(first) is False
    assert await coordinator.rerank_vision(second) is True
    # Each revision keeps its own verdict, and a verdict is not asked for twice.
    assert await coordinator.rerank_vision(first) is False
    # A hosted wire has no scoring model to ask, and nothing is asked on its behalf.
    assert await coordinator.rerank_vision(hosted) is None
    assert [call.args[0].model for call in resolve.await_args_list] == ["scorer-one", "scorer-two"]


async def test_a_rerank_verdict_that_cannot_be_told_is_remembered_until_the_catalogue_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.engine.ai.settings import RerankSettings

    image_capabilities, resolve = _stub_capabilities(monkeypatch, "unknown", "unknown", "unknown")
    coordinator, _health_updates, _roles = _coordinator(
        _config(), image_capabilities=image_capabilities
    )
    bindings = StaticBindings(revision="sha256:one").with_uses(
        rerank=RerankSettings(enabled=True, strategy="chat_llm_reranker"),
        scorer=ModelSettings(model="flaky", api_key="key"),
    )

    verdicts = [await coordinator.rerank_vision(bindings) for _ in range(3)]

    assert verdicts == [None, None, None]
    assert resolve.await_count == 1, "an unknown verdict is not asked for again by every retrieval"
    # What it was derived from changed: ask again, once.
    coordinator.invalidate_model_catalogue()
    assert await coordinator.rerank_vision(bindings) is None
    assert await coordinator.rerank_vision(bindings) is None
    assert resolve.await_count == 2


async def test_what_is_known_of_a_revision_is_kept_when_the_head_moves_and_health_follows_the_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_capabilities, resolve = _stub_capabilities(monkeypatch, "supported", "unsupported")
    coordinator, health_updates, first = _coordinator(
        _config(), image_capabilities=image_capabilities
    )
    second = StaticBindings(ModelSettings(model="second-query"), revision="sha256:second")

    coordinator.follow_head(first)
    await coordinator.probe_answer(first)
    assert health_updates[-1]["status"] == "supported"

    # The head moves: the new head's answer model has not been asked, and a probe of the revision
    # that is no longer the head does not speak for health.
    coordinator.follow_head(second)
    assert health_updates[-1]["status"] == "unknown"
    await coordinator.probe_answer(second)
    assert health_updates[-1]["status"] == "unsupported"
    await coordinator.refresh_answer(first)
    coordinator.follow_head(None)
    assert health_updates[-1]["status"] == "unknown"

    # Nothing was cleared by the move: the first revision still has its verdict, unasked.
    kept = coordinator.snapshot(first).answer
    assert kept is not None and kept.status == "supported"
    assert resolve.await_count == 2


@pytest.mark.parametrize("keyless_role", ["vlm", "query"])
async def test_a_role_whose_connection_holds_no_keys_leaves_the_bootstrap_working(
    monkeypatch: pytest.MonkeyPatch, keyless_role: str
) -> None:
    """Profiles come from a model's options, and only a probe, which is a call, needs its keys:
    a Connection that is revoked or cannot be opened leaves that capability unknown, and neither
    refuses the bootstrap nor the other role's probe."""
    from dlightrag.application.model_connections.registry import ModelConnectionRevoked

    image_capabilities, resolve = _stub_capabilities(monkeypatch, "supported")
    coordinator, _updates, bindings = _coordinator(_config(), image_capabilities=image_capabilities)
    bindings.fail_with, bindings.fail_roles = (
        ModelConnectionRevoked("c1"),
        frozenset({keyless_role}),
    )

    assert set(coordinator.current_profiles(bindings)) == set(CHAT_MODEL_SELECTORS)
    snapshot = await AnswerCapabilityView(coordinator).read(bindings)
    await coordinator.probe_vlm(bindings)

    assert resolve.await_count == 1  # the other role's probe was asked, and this one's was not
    assert (snapshot.answer.status if snapshot.answer else None) == (
        "unknown" if keyless_role == "query" else "supported"
    )
    assert coordinator.snapshot(bindings).vlm_status == (
        "unknown" if keyless_role == "vlm" else "supported"
    )
