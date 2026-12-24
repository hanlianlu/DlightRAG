# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model-identity gate for opaque provider reasoning replay."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dlightrag.engine.ai.fingerprints import ModelInvocationFingerprint
from dlightrag.engine.ai.messages import AssistantTurn

_ENVELOPE_KEY = "_dlightrag_replay"
_ENVELOPE_VERSION = 2
#: Envelope field on the turn where Claude thinking starts again: a provider refused the thinking
#: replayed before it, so no turn before the latest such mark is ever sent with its thinking.
_RESTART_KEY = "restarts_thinking"
#: Matches Claude generation major version (5+) across direct Anthropic, OpenRouter
#: (``anthropic/claude-*-5.*``), and cloud (Bedrock/Foundry) model identifiers,
#: excluding Claude 3.x/4.x and non-Claude models.
_CLAUDE_PREFIX_BOUND_RE = re.compile(
    r"(?:^|[./:-])claude-(?:[a-z]+-)?(?P<major>\d+)(?:[.-]\d+|\b)",
    re.IGNORECASE,
)
#: Payload keys that carry prefix-bound Claude 5+ thinking state: the native Anthropic wire
#: (``thinking_blocks``), OpenRouter chat completions (``reasoning_details``) and the Responses wire
#: (``response_replay``, whose native items hold the reasoning among the rest of the turn).
_CLAUDE_THINKING_PAYLOAD_KEYS = frozenset(
    {"thinking_blocks", "reasoning_details", "response_replay"}
)


class ProviderReplayError(ValueError):
    """Opaque replay claims the current invocation but violates its envelope contract."""


def bind_provider_replay(
    turn: AssistantTurn,
    fingerprint: ModelInvocationFingerprint,
    *,
    restarts_thinking: bool = False,
) -> AssistantTurn:
    """Bind opaque response state to its source model.

    ``restarts_thinking`` marks a turn answered without any replayed thinking, after a provider
    refused the history it was sent. The mark lives in the envelope, so such a turn is enveloped
    even when it carries no state of its own.
    """
    if turn.provider_state is None and not restarts_thinking:
        return turn
    identity = {
        "v": _ENVELOPE_VERSION,
        "provider": fingerprint.provider,
        "model": fingerprint.model,
        "endpoint_fingerprint": fingerprint.endpoint_fingerprint,
        "api_family": fingerprint.api_family,
    }
    if restarts_thinking:
        identity[_RESTART_KEY] = True
    return replace(
        turn,
        provider_state={_ENVELOPE_KEY: identity, "payload": turn.provider_state or {}},
    )


def messages_for_model(
    messages: list[dict[str, Any]],
    fingerprint: ModelInvocationFingerprint,
) -> list[dict[str, Any]]:
    """Unwrap same-model provider state and strip every cross-model opaque value.

    ``provider_state`` that names no source identity is stripped too: it cannot be
    replayed safely. Claude thinking is left out of every turn before the latest turn that
    restarted it, before unwrapping, while the envelope still names the model that made it.
    """
    restart = max(
        (
            index
            for index, message in enumerate(messages)
            if message.get("role") == "assistant"
            and _restarts_thinking(message.get("provider_state"))
        ),
        default=0,
    )
    prepared: list[dict[str, Any]] = []
    for index, source in enumerate(messages):
        if source.get("role") != "assistant":
            prepared.append(source)
            continue
        message = dict(strip_message_thinking_blocks(source) if index < restart else source)
        state = message.pop("provider_state", None)
        if _is_same_invocation_state(state, fingerprint) and isinstance(state, Mapping):
            if payload := state.get("payload"):
                message["provider_state"] = payload
        prepared.append(message)
    return prepared


def _restarts_thinking(state: object) -> bool:
    if not isinstance(state, Mapping):
        return False
    identity = state.get(_ENVELOPE_KEY)
    return isinstance(identity, Mapping) and identity.get(_RESTART_KEY) is True


def _is_same_invocation_state(
    state: object,
    fingerprint: ModelInvocationFingerprint,
) -> bool:
    if not isinstance(state, Mapping):
        return False
    identity = state.get(_ENVELOPE_KEY)
    if not isinstance(identity, Mapping):
        return False
    same_invocation = (
        identity.get("provider") == fingerprint.provider
        and identity.get("model") == fingerprint.model
        and identity.get("endpoint_fingerprint") == fingerprint.endpoint_fingerprint
        and identity.get("api_family") == fingerprint.api_family
    )
    if same_invocation and identity.get("v") != _ENVELOPE_VERSION:
        raise ProviderReplayError("provider replay envelope version is unsupported")
    return same_invocation


def requires_thinking_prefix_integrity(model: str | None) -> bool:
    """Whether ``model`` enforces Claude 5+ cryptographic thinking-block prefix binding.

    True for Claude 5+ generation models across direct Anthropic, cloud (Bedrock/Foundry),
    and OpenRouter (``anthropic/claude-*-5.*``) names. False for Claude 3.x/4.x (where
    manual extended thinking requires keeping active tool-loop thinking blocks intact and
    does not enforce Claude 5+ prefix binding) and non-Claude models.
    """
    if not isinstance(model, str) or not model.strip():
        return False
    match = _CLAUDE_PREFIX_BOUND_RE.search(model.strip())
    return match is not None and int(match.group("major")) >= 5


def strip_thinking_blocks(provider_state: Any) -> Any:
    """Return ``provider_state`` without invalidated Claude 5+ thinking state, or ``None``.

    - Bound replay envelopes (``{"_dlightrag_replay": ..., "payload": {...}}``): strips
      ``thinking_blocks``, OpenRouter ``reasoning_details`` and ``response_replay`` ONLY when
      ``_dlightrag_replay["model"]`` satisfies :func:`requires_thinking_prefix_integrity`.
      ``response_replay`` goes as a whole, so such a Responses turn is sent from its canonical
      text and calls. Every other model's state (Claude 3.7/4.x, DeepSeek
      ``reasoning_content`` / ``reasoning_details``, Gemini ``interaction_steps``, OpenAI
      ``response_replay``) is returned untouched. An envelope that restarts thinking keeps its
      mark even when nothing else is left of it.
    - Unbound raw payloads (no ``_dlightrag_replay`` envelope): strips ``thinking_blocks``
      for raw Anthropic fixtures and legacy unbound states.
    """
    if not isinstance(provider_state, Mapping):
        return provider_state
    identity = provider_state.get(_ENVELOPE_KEY)
    payload = provider_state.get("payload")
    if isinstance(identity, Mapping) and isinstance(payload, Mapping):
        model = identity.get("model")
        if not requires_thinking_prefix_integrity(model if isinstance(model, str) else None):
            return provider_state
        if not any(key in payload for key in _CLAUDE_THINKING_PAYLOAD_KEYS):
            return provider_state
        remaining = {
            key: value for key, value in payload.items() if key not in _CLAUDE_THINKING_PAYLOAD_KEYS
        }
        if not remaining and not _restarts_thinking(provider_state):
            return None
        return {**provider_state, "payload": remaining}
    if "thinking_blocks" not in provider_state:
        return provider_state
    remaining = {key: value for key, value in provider_state.items() if key != "thinking_blocks"}
    return remaining or None


def drop_replay_payload(provider_state: Any) -> Any:
    """What stays of ``provider_state`` once its turn's text no longer matches what the provider
    sent: nothing to replay, only the mark of a restarted thinking history, else ``None``."""
    if not _restarts_thinking(provider_state):
        return None
    return {**provider_state, "payload": {}}


def strip_message_thinking_blocks(message: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``message`` with any invalidated Claude 5+ thinking removed."""
    if message.get("role") != "assistant" or "provider_state" not in message:
        return message
    original = message["provider_state"]
    cleaned = strip_thinking_blocks(original)
    if cleaned is original:
        return message
    updated = dict(message)
    if cleaned is None:
        updated.pop("provider_state", None)
    else:
        updated["provider_state"] = cleaned
    return updated


__all__ = [
    "ProviderReplayError",
    "bind_provider_replay",
    "drop_replay_payload",
    "messages_for_model",
    "requires_thinking_prefix_integrity",
    "strip_message_thinking_blocks",
    "strip_thinking_blocks",
]
