# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The errors a Run raises that no product's taxonomy owns.

Input a caller got wrong, two tools that share a name: the Run layer raises these whichever
product started the Run. Answer's taxonomy (``application/answer/errors.py``) derives its own
input rejections from ``RunInputError`` and classifies all of them, so a rejection the Run layer
raises keeps the public kind and message it always had.
"""

from __future__ import annotations

ANSWER_INPUT_OVERFLOW = "answer_input_overflow"
#: The provider refused a request as over the model's context window, and no earlier part of the
#: conversation is left to summarize to make it fit.
ANSWER_CONTEXT_OVERFLOW = "answer_context_overflow"
#: Every attempt to summarize the earlier part of a conversation that had grown too long failed.
ANSWER_COMPACTION_FAILED = "answer_compaction_failed"
#: The model ended a turn at its output limit before it wrote any answer or called any tool, and
#: nothing in the conversation could be summarized to leave it more room.
ANSWER_OUTPUT_TRUNCATED = "answer_output_truncated"
#: The model provider deterministically rejected a request (for example HTTP 400, 401, 402, 403,
#: or an unsupported reasoning control); the message carries the sanitized verdict and HTTP status.
PROVIDER_REQUEST_REJECTED = "provider_request_rejected"
INVALID_TOOL_CONFIGURATION = "invalid_tool_configuration"

#: What a reader is told for each: static, so the Web localizes it as it stands.
ANSWER_CONTEXT_OVERFLOW_MESSAGE = (
    "This conversation no longer fits the context window of the model, and none of its earlier "
    "part can be summarized to make room. Start a new conversation, or send a shorter message."
)
ANSWER_COMPACTION_FAILED_MESSAGE = (
    "This conversation grew past what the model can read, and summarizing its earlier part "
    "failed. Try again; if it fails again, start a new conversation."
)
ANSWER_OUTPUT_TRUNCATED_MESSAGE = (
    "The model reached its output limit before it wrote any answer. Try again, or ask again at "
    "a lower effort."
)


class RunInputError(ValueError):
    """Run input rejected with a client-safe message and stable kind.

    Subclasses must construct ``public_message`` only from sanitized content.
    """

    def __init__(self, public_message: str, *, error_kind: str) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.error_kind = error_kind


class RunInputOverflowError(RunInputError):
    """Run inputs exceed the packable context capacity."""

    def __init__(self, public_message: str) -> None:
        super().__init__(public_message, error_kind=ANSWER_INPUT_OVERFLOW)


class InvalidToolConfigurationError(RuntimeError):
    """A run composed two peer tools that share one model-visible name.

    Tool names are server-defined, so a collision is a server composition
    failure, not caller input: it never becomes a validation rejection. The
    exception string names the colliding tools for operators, while
    ``public_message`` stays generic for every client surface.
    """

    def __init__(self, duplicate_names: tuple[str, ...]) -> None:
        super().__init__(f"Duplicate answer tool names: {', '.join(duplicate_names)}")
        self.error_kind = INVALID_TOOL_CONFIGURATION
        self.public_message = "Answer tooling is misconfigured."


__all__ = [
    "ANSWER_COMPACTION_FAILED",
    "ANSWER_COMPACTION_FAILED_MESSAGE",
    "ANSWER_CONTEXT_OVERFLOW",
    "ANSWER_CONTEXT_OVERFLOW_MESSAGE",
    "ANSWER_INPUT_OVERFLOW",
    "ANSWER_OUTPUT_TRUNCATED",
    "ANSWER_OUTPUT_TRUNCATED_MESSAGE",
    "INVALID_TOOL_CONFIGURATION",
    "PROVIDER_REQUEST_REJECTED",
    "InvalidToolConfigurationError",
    "RunInputError",
    "RunInputOverflowError",
]
