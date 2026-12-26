# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Lightweight token estimation and conversation history truncation.

Provides a consistent backend token estimator for planner history truncation.

Three density buckets:
  - **Dense** (~1 token / 1.5 chars): CJK ideographs, Japanese kana, Korean hangul
  - **Latin-extended** (~1 token / 3 chars): accented Latin, Cyrillic, Greek, Thai,
    Arabic, Hebrew, Devanagari, and other non-ASCII scripts
  - **ASCII** (~1 token / 4 chars): basic Latin, digits, punctuation
"""

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from typing import Any

from dlightrag.engine.ai.messages import LOADED_TOOLS, ToolDefinition

# Dense-bucket class and its complement. The CJK range already contains kana and
# the katakana extensions, so those need no separate clause.
_DENSE = r"\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\ufe30-\ufe4f"
_DENSE_RE = re.compile(f"[{_DENSE}]")
_NON_DENSE_RE = re.compile(f"[^{_DENSE}]")

# Loosest bucket is 4 chars per token, so a budget can never span more chars.
_MAX_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimate the number of LLM tokens in *text*.

    Uses character-class heuristics — no tokenizer dependency.
    """
    total = len(text)
    if not total:
        return 0
    if text.isascii():
        return math.ceil(total / 4)

    ascii_chars = len(text.encode("ascii", "ignore"))
    non_ascii = total - ascii_chars
    # A substitution costs what it deletes, so strip whichever class is smaller.
    if non_ascii * 2 < total:
        dense_chars = total - len(_DENSE_RE.sub("", text))
    else:
        dense_chars = len(_NON_DENSE_RE.sub("", text))

    return (
        math.ceil(ascii_chars / 4)
        + math.ceil(dense_chars / 1.5)
        + math.ceil((non_ascii - dense_chars) / 3)
    )


def truncate_to_estimated_tokens(text: str, token_budget: int) -> str:
    """Return the longest text prefix within the estimator-based token budget."""
    if token_budget <= 0:
        return ""
    if estimate_tokens(text) <= token_budget:
        return text.strip()
    low = 0
    high = min(len(text), token_budget * _MAX_CHARS_PER_TOKEN)
    while low < high:
        midpoint = (low + high + 1) // 2
        if estimate_tokens(text[:midpoint]) <= token_budget:
            low = midpoint
        else:
            high = midpoint - 1
    return text[:low].rstrip()


def estimate_content_tokens(content: Any) -> int:
    """Estimate tokens for one message content string or multimodal block list."""
    if isinstance(content, str):
        return estimate_tokens(content)
    if isinstance(content, list):
        total = 0
        for block in content:
            if isinstance(block, str):
                total += estimate_tokens(block)
            elif isinstance(block, dict):
                text = str(block.get("text", ""))
                total += estimate_tokens(text)
                # Image token accounting is provider/model-specific. Without a
                # resolved model fact, count/byte budgets govern image blocks and
                # this text estimator deliberately adds no guessed token charge.
            # Skip unknown types
        return total
    return estimate_tokens(str(content))


def _estimate_provider_state_tokens(state: Any) -> int:
    """Estimate incremental wire tokens carried by ``provider_state``.

    Avoids three systematic distortions on thinking models:
    1. Unwraps the internal ``_dlightrag_replay`` identity envelope (never sent on the wire).
    2. Never double-counts ``content`` or ``tool_calls`` already embedded inside OpenAI Responses
       ``response_replay`` items or Gemini ``interaction_steps``.
    3. Never counts opaque base64 ciphertexts or cryptographic signatures
       (``encrypted_content``, ``signature``, ``redacted_thinking.data``,
       ``reasoning.encrypted.data``) as plaintext; provider-billed anchoring captures actual
       accounting for opaque blobs on the next turn.
    """
    if not state:
        return 0
    if isinstance(state, Mapping):
        if "_dlightrag_replay" in state and "payload" in state:
            return _estimate_provider_state_tokens(state.get("payload"))
        total = 0
        unknown: dict[str, Any] = {}
        for key, value in state.items():
            if key == "reasoning_content":
                if isinstance(value, str):
                    total += estimate_tokens(value)
            elif key == "reasoning_details":
                if isinstance(value, list):
                    for item in value:
                        if not isinstance(item, Mapping):
                            continue
                        for text_key in ("text", "summary", "thinking"):
                            piece = item.get(text_key)
                            if isinstance(piece, str) and piece:
                                total += estimate_tokens(piece)
            elif key == "thinking_blocks":
                if isinstance(value, list):
                    for block in value:
                        if isinstance(block, Mapping) and block.get("type") == "thinking":
                            thinking = block.get("thinking")
                            if isinstance(thinking, str) and thinking:
                                total += estimate_tokens(thinking)
            elif key == "response_replay":
                if isinstance(value, Mapping) and isinstance(value.get("items"), list):
                    for item in value["items"]:
                        if not isinstance(item, Mapping) or item.get("type") != "reasoning":
                            continue
                        content_parts = [
                            str(part.get("text", ""))
                            for part in (item.get("content") or ())
                            if isinstance(part, Mapping)
                            and part.get("type") == "reasoning_text"
                            and part.get("text")
                        ]
                        if content_parts:
                            total += sum(estimate_tokens(part) for part in content_parts)
                        else:
                            for part in item.get("summary") or ():
                                if (
                                    isinstance(part, Mapping)
                                    and part.get("type") == "summary_text"
                                    and part.get("text")
                                ):
                                    total += estimate_tokens(str(part["text"]))
            elif key == "interaction_steps":
                if isinstance(value, list):
                    for step in value:
                        if not isinstance(step, Mapping) or step.get("type") != "thought":
                            continue
                        for part in step.get("summary") or ():
                            if (
                                isinstance(part, Mapping)
                                and part.get("type") == "text"
                                and part.get("text")
                            ):
                                total += estimate_tokens(str(part["text"]))
            else:
                unknown[key] = value
        if unknown:
            total += estimate_tokens(json.dumps(unknown, ensure_ascii=False, default=str))
        return total
    return estimate_tokens(json.dumps(state, ensure_ascii=False, default=str))


def declaration_tokens(
    definitions: Iterable[ToolDefinition | Mapping[str, Any]],
) -> int:
    """The token estimate of one array of tool definitions: a request's tools, or what one load brought.

    It is the exact serialization every accounting site measures: acceptance, Run-plan
    accounting, compaction, and the projections that state what a tool surface costs. A
    pinned Run plan holds its definitions as JSON objects while a live Tool holds the one
    definition it generated, so both shapes measure the same.
    """
    payload: list[dict[str, Any]] = []
    for definition in definitions:
        if isinstance(definition, Mapping):
            payload.append(dict(definition))
        else:
            payload.append(asdict(definition))
    return estimate_tokens(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate a rendered chat request, including per-message framing."""
    total = 2  # assistant priming / provider framing reserve
    for message in messages:
        total += 4
        total += estimate_tokens(str(message.get("role") or ""))
        total += estimate_content_tokens(message.get("content", ""))
        tool_calls = message.get("tool_calls")
        if tool_calls:
            total += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False, default=str))
        provider_state = message.get("provider_state")
        if provider_state:
            total += _estimate_provider_state_tokens(provider_state)
        loaded = message.get(LOADED_TOOLS)
        if loaded:
            total += declaration_tokens(loaded)
    return total
