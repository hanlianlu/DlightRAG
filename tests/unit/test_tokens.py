# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for dlightrag.engine.ai.tokens."""

from collections.abc import Mapping

from dlightrag.engine.ai.tokens import (
    estimate_content_tokens,
    estimate_messages_tokens,
    estimate_tokens,
)


class TestEstimateTokens:
    """Token estimation across script families."""

    def test_ascii_only(self) -> None:
        # 11 ASCII chars / 4 ≈ 3 tokens
        assert estimate_tokens("hello world") == 3

    def test_cjk_chinese(self) -> None:
        # 4 CJK chars / 1.5 ≈ 3 tokens
        assert estimate_tokens("你好世界") == 3

    def test_japanese_kana(self) -> None:
        # 5 kana chars / 1.5 ≈ 4 tokens
        assert estimate_tokens("こんにちは") == 4

    def test_korean_hangul(self) -> None:
        # 5 hangul chars / 1.5 ≈ 4 tokens
        assert estimate_tokens("안녕하세요") == 4

    def test_latin_extended_german(self) -> None:
        # "Üntersuchung" — Ü is latin-ext (1 char / 3), rest is ASCII (11 chars / 4)
        result = estimate_tokens("Üntersuchung")
        assert result == 4  # ceil(11/4) + ceil(1/3) = 3 + 1

    def test_mixed_scripts(self) -> None:
        # "hello 你好 Grüße"
        # ASCII: "hello " + "e" = 7, Dense: "你好" = 2, LatinExt: "Grüß" = 4 (ü, ß are ext)
        result = estimate_tokens("hello 你好 Grüße")
        assert result > 0

    def test_empty_string(self) -> None:
        assert estimate_tokens("") == 0

    def test_french_accents(self) -> None:
        # "résumé" — r, s, u, m are ASCII (4), é×2 are latin-ext (2)
        result = estimate_tokens("résumé")
        assert result == 2  # ceil(4/4) + ceil(2/3) = 1 + 1

    def test_swedish(self) -> None:
        # "åäö" — all latin-ext
        result = estimate_tokens("åäö")
        assert result == 1  # ceil(3/3) = 1

    def test_image_blocks_add_no_provider_independent_token_guess(self) -> None:
        image = {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAA"},
        }

        assert estimate_content_tokens([image]) == 0
        assert estimate_content_tokens([image, {"type": "text", "text": "abcd"}]) == 1


class TestEstimateMessagesTokensProviderState:
    """Wire-semantic provider_state estimation avoids double-counting and ciphertext inflation."""

    @staticmethod
    def _wrap(payload: Mapping[str, object]) -> dict[str, object]:
        return {
            "_dlightrag_replay": {
                "v": 2,
                "provider": "openai",
                "model": "gpt-6.3-astra",
                "endpoint_fingerprint": "https://api.openai.com/v1",
                "api_family": "response",
            },
            "payload": payload,
        }

    def test_internal_replay_envelope_adds_zero_tokens(self) -> None:
        raw_state = {"reasoning_content": "step by step reasoning text"}
        unwrapped = [
            {"role": "assistant", "content": "answer", "provider_state": raw_state},
        ]
        wrapped = [
            {"role": "assistant", "content": "answer", "provider_state": self._wrap(raw_state)},
        ]
        assert estimate_messages_tokens(wrapped) == estimate_messages_tokens(unwrapped)
        plain = [{"role": "assistant", "content": "answer"}]
        assert estimate_messages_tokens(wrapped) - estimate_messages_tokens(plain) == (
            estimate_tokens("step by step reasoning text")
        )

    def test_openai_response_replay_does_not_double_count_content_calls_or_ciphertext(
        self,
    ) -> None:
        long_text = "Detailed financial analysis. " * 200
        long_args = '{"query": "' + "x" * 2_000 + '"}'
        tool_call = {
            "id": "call-1",
            "type": "function",
            "function": {"name": "search", "arguments": long_args},
        }
        plain = [{"role": "assistant", "content": long_text, "tool_calls": [tool_call]}]
        with_replay = [
            {
                "role": "assistant",
                "content": long_text,
                "tool_calls": [tool_call],
                "provider_state": self._wrap(
                    {
                        "response_replay": {
                            "v": 1,
                            "items": [
                                {
                                    "id": "rs-1",
                                    "type": "reasoning",
                                    "status": "completed",
                                    "summary": [{"type": "summary_text", "text": "Brief plan."}],
                                    "encrypted_content": "A" * 40_000,
                                },
                                {
                                    "id": "msg-1",
                                    "type": "message",
                                    "role": "assistant",
                                    "status": "completed",
                                    "content": [{"type": "output_text", "text": long_text}],
                                },
                                {
                                    "id": "fc-1",
                                    "type": "function_call",
                                    "status": "completed",
                                    "call_id": "call-1",
                                    "name": "search",
                                    "arguments": long_args,
                                },
                            ],
                        }
                    }
                ),
            }
        ]
        delta = estimate_messages_tokens(with_replay) - estimate_messages_tokens(plain)
        assert delta == estimate_tokens("Brief plan.")

    def test_gemini_interaction_steps_does_not_double_count_output_calls_or_signature(
        self,
    ) -> None:
        long_text = "Quarterly revenue breakdown. " * 200
        tool_call = {
            "id": "call-1",
            "type": "function",
            "function": {"name": "read_resource", "arguments": '{"id": "' + "y" * 2_000 + '"}'},
        }
        plain = [{"role": "assistant", "content": long_text, "tool_calls": [tool_call]}]
        with_steps = [
            {
                "role": "assistant",
                "content": long_text,
                "tool_calls": [tool_call],
                "provider_state": self._wrap(
                    {
                        "interaction_steps": [
                            {
                                "type": "thought",
                                "summary": [{"type": "text", "text": "Checking filing."}],
                                "signature": "Z" * 20_000,
                            },
                            {
                                "type": "model_output",
                                "content": [{"type": "text", "text": long_text}],
                            },
                            {
                                "type": "function_call",
                                "id": "call-1",
                                "name": "read_resource",
                                "arguments": {"id": "y" * 2_000},
                            },
                        ]
                    }
                ),
            }
        ]
        delta = estimate_messages_tokens(with_steps) - estimate_messages_tokens(plain)
        assert delta == estimate_tokens("Checking filing.")

    def test_anthropic_and_openrouter_reasoning_skip_opaque_signatures_and_encrypted_data(
        self,
    ) -> None:
        plain = [{"role": "assistant", "content": "done"}]
        anthropic = [
            {
                "role": "assistant",
                "content": "done",
                "provider_state": self._wrap(
                    {
                        "thinking_blocks": [
                            {
                                "type": "thinking",
                                "thinking": "Verify numbers.",
                                "signature": "S" * 10_000,
                            },
                            {"type": "redacted_thinking", "data": "R" * 10_000},
                        ]
                    }
                ),
            }
        ]
        openrouter = [
            {
                "role": "assistant",
                "content": "done",
                "provider_state": self._wrap(
                    {
                        "reasoning_details": [
                            {"type": "reasoning.summary", "summary": "Verify numbers."},
                            {"type": "reasoning.encrypted", "data": "E" * 10_000},
                        ]
                    }
                ),
            }
        ]
        expected = estimate_tokens("Verify numbers.")
        assert estimate_messages_tokens(anthropic) - estimate_messages_tokens(plain) == expected
        assert estimate_messages_tokens(openrouter) - estimate_messages_tokens(plain) == expected
