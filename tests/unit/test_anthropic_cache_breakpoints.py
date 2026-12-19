# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Where the Anthropic adapter puts the four cache breakpoints a request may carry (ADR 0015).

The lookback an earlier write is found by is modelled here from Anthropic's documentation: from a
breakpoint the system checks at most 20 positions, the breakpoint's own block the first, for the
prefix some earlier request wrote at a breakpoint of its own. Every block counts as one position,
which is how Bedrock, Vertex AI, Foundry and the endpoints that imitate the API count; Anthropic's
own API counts a run of ``tool_use`` blocks as one, and so a run of ``tool_result`` blocks, and so
can only find more than this model does.
"""

import hashlib
import json
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from dlightrag.engine.ai.messages import ToolDefinition
from dlightrag.engine.ai.providers import (
    _PROVIDER_CLASSES,  # pyright: ignore[reportPrivateUsage]
    get_provider,
)
from dlightrag.engine.ai.providers.anthropic_native import (
    AnthropicProvider,
    _marked,  # pyright: ignore[reportPrivateUsage]
)

_LOOKBACK = 20
_TOOL = ToolDefinition(
    name="read",
    description="Read a file.",
    parameters={"type": "object", "properties": {}, "additionalProperties": False},
)


async def _sent(
    messages: list[dict[str, Any]], stable_prefix: int | None, *, base_url: str | None = None
) -> dict[str, Any]:
    """The request the adapter hands the SDK for one tool turn of ``messages``."""
    provider = cast(
        AnthropicProvider, get_provider("anthropic", api_key="test-key", base_url=base_url)
    )
    response = SimpleNamespace(
        content=[], stop_reason="end_turn", usage=SimpleNamespace(input_tokens=8, output_tokens=3)
    )
    with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
        sdk.return_value.messages.create = AsyncMock(return_value=response)
        cast(Any, provider)._client = None
        await provider.complete_tool_turn(
            messages, "claude-sonnet-5-5", tools=[_TOOL], stable_prefix=stable_prefix
        )
    return cast(dict[str, Any], sdk.return_value.messages.create.call_args[1])


def _blocks(request: dict[str, Any]) -> list[dict[str, Any]]:
    """The request's blocks in the order Anthropic reads a prefix: the Tools, the system message,
    then the messages."""
    blocks: list[dict[str, Any]] = [*request.get("tools", []), *request.get("system", [])]
    for message in request["messages"]:
        content = message["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        blocks.extend({**block, "role": message["role"]} for block in content)
    return blocks


def _breakpoints(request: dict[str, Any]) -> list[int]:
    return [i for i, block in enumerate(_blocks(request)) if "cache_control" in block]


class _Cache:
    """What the provider has stored: the hash of the prefix ending at each block a request marked."""

    def __init__(self) -> None:
        self._entries: set[str] = set()

    @staticmethod
    def _prefix_hashes(request: dict[str, Any]) -> list[str]:
        digest = hashlib.sha256()
        hashes: list[str] = []
        for block in _blocks(request):
            digest.update(
                json.dumps(
                    {key: value for key, value in block.items() if key != "cache_control"},
                    sort_keys=True,
                ).encode()
            )
            hashes.append(digest.copy().hexdigest())
        return hashes

    def read(self, request: dict[str, Any], *, only: Sequence[int] | None = None) -> int | None:
        """The block the deepest cache hit ends at, looking back from ``only`` or from every
        breakpoint of the request."""
        hashes = self._prefix_hashes(request)
        found = [
            position
            for breakpoint in (_breakpoints(request) if only is None else only)
            for position in range(breakpoint, max(breakpoint - _LOOKBACK, -1), -1)
            if hashes[position] in self._entries
        ]
        return max(found, default=None)

    def write(self, request: dict[str, Any]) -> None:
        hashes = self._prefix_hashes(request)
        self._entries.update(hashes[breakpoint] for breakpoint in _breakpoints(request))


def _calls(count: int, tag: str) -> list[dict[str, Any]]:
    """One assistant turn of ``count`` parallel calls and the ``count`` results that answer them."""
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"{tag}{i}", "function": {"name": "read", "arguments": "{}"}}
                for i in range(count)
            ],
        },
        *(
            {"role": "tool", "tool_call_id": f"{tag}{i}", "content": f"result {tag}{i}"}
            for i in range(count)
        ),
    ]


def _a_request(transcript: list[dict[str, Any]], tail: str) -> tuple[list[dict[str, Any]], int]:
    """What a Run sends: the system prompt, the transcript so far, then the tail it composes for
    this request alone. The stable prefix is the system prompt and the transcript."""
    messages = [{"role": "system", "content": "You are DlightRAG."}, *transcript]
    return [*messages, {"role": "user", "content": tail}], len(messages)


def _marked_messages(request: dict[str, Any]) -> list[int]:
    """The indices, among the messages sent, of those that carry a breakpoint."""
    return [
        index
        for index, message in enumerate(request["messages"])
        if "cache_control" in json.dumps(message)
    ]


class TestTheLookbackTheBreakpointsAreMeasuredBy:
    @pytest.mark.asyncio
    async def test_a_turn_that_adds_more_blocks_than_the_window_still_finds_the_previous_write(
        self,
    ):
        """Twenty-five parallel calls and their results are fifty-one positions past the end of the
        previous request, where one breakpoint looks back over twenty. The earlier breakpoint stands
        at that end, so the entry the previous request wrote is read and not written again."""
        cache = _Cache()
        question = {"role": "user", "content": "Read all of them."}
        transcript: list[dict[str, Any]] = [question]
        previous_end: int | None = None
        for turn in range(3):
            request = await _sent(*_a_request(transcript, f"The date, turn {turn}."))
            tail = _breakpoints(request)[-1]
            if previous_end is None:
                assert cache.read(request) is None
            else:
                # The premise: the later breakpoint alone looks back over nothing the last wrote.
                assert tail - previous_end >= _LOOKBACK
                assert cache.read(request, only=[tail]) is None
                assert cache.read(request) == previous_end
            cache.write(request)
            previous_end = tail
            transcript += _calls(25, f"t{turn}")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("count", [1, 9, 10, 25, 60])
    async def test_every_request_of_a_run_reads_what_the_one_before_it_wrote(self, count: int):
        cache = _Cache()
        transcript: list[dict[str, Any]] = [{"role": "user", "content": "Question."}]
        previous_end: int | None = None
        for turn in range(4):
            request = await _sent(*_a_request(transcript, f"The date, turn {turn}."))
            if previous_end is not None:
                assert cache.read(request) == previous_end
            cache.write(request)
            previous_end = _breakpoints(request)[-1]
            transcript += _calls(count, f"t{turn}")

    @pytest.mark.asyncio
    async def test_a_follow_up_run_reads_where_the_run_before_it_ended(self):
        """The Session fold carries the last Run's transcript and its answer, and the new question
        follows: the block before that answer is where the last Run's final request ended."""
        cache = _Cache()
        first = [{"role": "user", "content": "Q1."}, *_calls(25, "a")]
        request = await _sent(*_a_request(first, "The date."))
        cache.write(request)
        ended = _breakpoints(request)[-1]

        second = [
            *first,
            {"role": "assistant", "content": "The answer."},
            {"role": "user", "content": "Q2."},
        ]
        request = await _sent(*_a_request(second, "The date, later."))
        assert cache.read(request) == ended


class TestWhereTheTranscriptCarriesItsBreakpoints:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("transcript", "marked"),
        [
            # The question alone: its end is the one breakpoint, there is no earlier turn.
            ([{"role": "user", "content": "Q."}], [0]),
            # One turn: the earlier breakpoint is the question, the later the merged results.
            ([{"role": "user", "content": "Q."}, *_calls(2, "a")], [0, 2]),
            # Two turns: the earlier is the end of the first turn's results.
            (
                [{"role": "user", "content": "Q."}, *_calls(2, "a"), *_calls(3, "b")],
                [2, 4],
            ),
            # A follow-up: the answer is the last assistant turn, and the question before it is
            # the earlier breakpoint.
            (
                [
                    {"role": "user", "content": "Q1."},
                    {"role": "assistant", "content": "A1."},
                    {"role": "user", "content": "Q2."},
                ],
                [0, 2],
            ),
            # A steer after the results is part of the transcript and takes the later one.
            (
                [
                    {"role": "user", "content": "Q."},
                    *_calls(2, "a"),
                    {"role": "user", "content": "Steer."},
                ],
                [0, 3],
            ),
        ],
    )
    async def test_the_earlier_one_stands_before_the_last_assistant_turn_of_the_prefix(
        self, transcript: list[dict[str, Any]], marked: list[int]
    ):
        request = await _sent(*_a_request(transcript, "The date."))
        assert _marked_messages(request) == marked

    @pytest.mark.asyncio
    async def test_an_assistant_turn_that_holds_no_block_a_marker_may_sit_on_is_stepped_over(self):
        thinking_only: dict[str, Any] = {
            "role": "assistant",
            "content": "",
            "provider_state": {
                "thinking_blocks": [{"type": "thinking", "thinking": "Hm.", "signature": "s"}]
            },
        }
        transcript = [
            {"role": "user", "content": "Q1."},
            {"role": "assistant", "content": "A1."},
            {"role": "user", "content": "Q2."},
            thinking_only,
        ]
        request = await _sent(*_a_request(transcript, "The date."))
        # The prefix ends at the thinking-only turn, which holds nothing to mark: the question
        # before it is the later breakpoint, and the earlier one stands before the answer.
        assert _marked_messages(request) == [0, 2]

    @pytest.mark.asyncio
    async def test_a_prefix_of_no_message_marks_no_message(self):
        """A request whose whole stable prefix is the system prompt has no transcript for a
        breakpoint to end: the tail it composes is not marked in its place."""
        request = await _sent(
            [{"role": "system", "content": "S."}, {"role": "user", "content": "T."}], 1
        )
        assert _marked_messages(request) == []
        assert "cache_control" in json.dumps(request["system"])
        assert "cache_control" in json.dumps(request["tools"])
        assert json.dumps(request["messages"]).count("cache_control") == 0

    @pytest.mark.asyncio
    async def test_a_request_that_names_no_prefix_is_marked_on_its_last_message_only(self):
        request = await _sent(
            [
                {"role": "system", "content": "S."},
                {"role": "user", "content": "Q."},
                {"role": "assistant", "content": "A."},
                {"role": "user", "content": "Q2."},
            ],
            None,
        )
        assert _marked_messages(request) == [2]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("count", [0, 1, 3, 30])
    async def test_a_request_never_carries_more_than_the_four_the_api_allows(self, count: int):
        transcript = [{"role": "user", "content": "Q."}, *_calls(count, "a"), *_calls(count, "b")]
        request = await _sent(*_a_request(transcript, "The date."))
        assert len(_breakpoints(request)) <= 4


class TestWhatABreakpointCannotSitOn:
    @pytest.mark.parametrize(
        "message",
        [
            {"role": "user", "content": ""},
            {"role": "user", "content": []},
            {"role": "user", "content": [{"type": "text", "text": ""}]},
            {
                "role": "user",
                "content": [{"type": "text", "text": "kept"}, {"type": "text", "text": ""}],
            },
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Hm.", "signature": "s"}],
            },
            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "x"}]},
        ],
    )
    def test_a_message_whose_last_block_takes_no_marker_is_left_as_it_is(
        self, message: dict[str, Any]
    ):
        assert _marked(message) is None

    def test_a_message_that_ends_in_text_or_a_tool_block_is_marked_on_that_block(self):
        marker = {"type": "ephemeral"}
        assert _marked({"role": "user", "content": "kept"}) == {
            "role": "user",
            "content": [{"type": "text", "text": "kept", "cache_control": marker}],
        }
        marked = _marked(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": ""},
                    {"type": "tool_result", "tool_use_id": "b", "content": ""},
                ],
            }
        )
        assert marked is not None
        assert "cache_control" not in marked["content"][0]
        assert marked["content"][1]["cache_control"] == marker

    @pytest.mark.asyncio
    async def test_a_prefix_that_ends_in_an_empty_text_is_marked_at_the_message_before(self):
        """Anthropic answers a marker on an empty text block with a 400."""
        transcript = [
            {"role": "user", "content": "Q."},
            {"role": "assistant", "content": "A."},
            {"role": "user", "content": ""},
        ]
        request = await _sent(*_a_request(transcript, "The date."))
        assert _marked_messages(request) == [0, 1]
        assert "cache_control" not in json.dumps(request["messages"][2])


class TestWhichWiresCacheByMarker:
    @pytest.mark.parametrize(
        ("name", "family"),
        [
            ("anthropic", "chat_completion"),
            ("openai", "chat_completion"),
            ("openai", "response"),
            ("gemini", "chat_completion"),
            ("gemini", "interactions"),
        ],
    )
    def test_only_the_anthropic_wire_is_told_where_the_stable_prefix_ends(
        self, name: str, family: str
    ):
        provider = get_provider(name, api_key="test-key", api_family=cast(Any, family))
        assert provider.marks_cache_prefix is (name == "anthropic")

    def test_every_provider_the_registry_knows_has_its_answer_here(self):
        """A provider added to the registry has to be placed in the table above."""
        assert sorted(_PROVIDER_CLASSES) == ["anthropic", "gemini", "openai"]


#: Where Anthropic documents a one-hour lifetime: the API itself (no base URL names it), and the
#: platforms a Messages client reaches by base URL.
_KEEPS_AN_HOUR = [
    None,
    "https://api.anthropic.com",
    "https://api.anthropic.com/v1",
    "https://example-resource.services.ai.azure.com/anthropic/",
    "https://bedrock-mantle.us-east-1.api.aws/anthropic",
    "https://aws-external-anthropic.us-west-2.api.aws",
]
#: Everything else is a gateway or a service that imitates the API, which has no documented
#: answer for a field it did not expect; one that only looks like a platform is one of them.
_KEEPS_THE_DEFAULT = [
    "https://gateway.example.com/v1",
    "https://api.deepseek.com/anthropic",
    "https://example-resource.services.ai.azure.com.gateway.example.com/anthropic",
    "https://services.ai.azure.com.example.com/anthropic",
    "https://bedrock-mantle.us-east-1.api.aws.example.com/anthropic",
    "https://example.api.aws",
    "http://localhost:4000",
]


def _lifetimes(request: dict[str, Any]) -> list[str | None]:
    """What each breakpoint of the request asks its entry to live, in prefix order."""
    return [
        block["cache_control"].get("ttl") for block in _blocks(request) if "cache_control" in block
    ]


class TestHowLongAnEntryLives:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("base_url", _KEEPS_AN_HOUR)
    async def test_every_breakpoint_of_a_tool_turn_asks_for_an_hour_where_an_hour_is_kept(
        self, base_url: str | None
    ):
        """A Run's requests are minutes apart and a person reads an answer for longer: the lifetime
        runs from the start of the request that wrote or read an entry, so five minutes is gone
        by the next one."""
        transcript = [{"role": "user", "content": "Q."}, *_calls(2, "a")]
        request = await _sent(*_a_request(transcript, "The date."), base_url=base_url)

        # The Tool set, the system block, the end of the previous request and the end of this one.
        assert _lifetimes(request) == ["1h"] * 4
        assert cast(
            AnthropicProvider, get_provider("anthropic", base_url=base_url)
        ).caches_for_an_hour

    @pytest.mark.asyncio
    @pytest.mark.parametrize("base_url", _KEEPS_THE_DEFAULT)
    async def test_no_breakpoint_says_how_long_where_an_hour_is_not_documented(self, base_url: str):
        transcript = [{"role": "user", "content": "Q."}, *_calls(2, "a")]
        request = await _sent(*_a_request(transcript, "The date."), base_url=base_url)

        # Still four breakpoints, each the bare default, so the request carries nothing a gateway
        # that does not know a lifetime could refuse.
        assert _lifetimes(request) == [None] * 4
        assert not cast(
            AnthropicProvider, get_provider("anthropic", base_url=base_url)
        ).caches_for_an_hour

    @pytest.mark.asyncio
    async def test_a_single_use_request_keeps_the_default_lifetime_on_an_endpoint_that_keeps_an_hour(
        self,
    ):
        """A summary of a transcript, or a one-line completion, is read once: an hour at twice the
        price would be paid for an entry nothing returns to."""
        provider = cast(AnthropicProvider, get_provider("anthropic", api_key="test-key"))
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="reply")], stop_reason="end_turn", usage=None
        )
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, provider)._client = None
            await provider.complete(
                [{"role": "system", "content": "S."}, {"role": "user", "content": "Q."}],
                "claude-sonnet-5-5",
            )

        request = sdk.return_value.messages.create.call_args[1]
        assert provider.caches_for_an_hour
        assert _lifetimes(request) == [None, None]
