# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Shared answer error taxonomy (design §14.2).

One error-kind vocabulary and classifier consumed by every surface (Web SSE,
REST, MCP) so callers can branch on a stable, machine-readable ``error_kind``
instead of parsing free-form messages. Caller input rejections derive from
``RunInputError``; server-side failures such as
``InvalidToolConfigurationError`` stand outside it so no surface reports them as
validation. A refusal by a Runtime Policy (``ACTIVE_RUN_LIMIT``) is neither: admission
raises it as an Application error, and the kind is named here so every surface says it alike.

The input rejections and the tool collision the Run layer raises itself live in
``engine.agent.run.errors``; this vocabulary lists their kinds with the rest, and
``classify_answer_error`` reads them all.
"""

from __future__ import annotations

from dlightrag.engine.agent.run.errors import (
    ANSWER_COMPACTION_FAILED,
    ANSWER_COMPACTION_FAILED_MESSAGE,
    ANSWER_CONTEXT_OVERFLOW,
    ANSWER_CONTEXT_OVERFLOW_MESSAGE,
    ANSWER_INPUT_OVERFLOW,
    ANSWER_OUTPUT_TRUNCATED,
    ANSWER_OUTPUT_TRUNCATED_MESSAGE,
    INVALID_TOOL_CONFIGURATION,
    PROVIDER_REQUEST_REJECTED,
    InvalidToolConfigurationError,
    RunInputError,
)
from dlightrag.engine.agent.session.provider_failures import (
    reasoning_control_rejection_message,
)

CURRENT_IMAGES_UNSUPPORTED = "current_images_unsupported"
CURRENT_IMAGE_LIMIT_EXCEEDED = "current_image_limit_exceeded"
ANSWER_IMAGE_CAPABILITY_UNKNOWN = "answer_image_capability_unknown"
ANSWER_STREAM_FAILED = "answer_stream_failed"
ANSWER_RESOURCE_INVALID = "answer_resource_invalid"
UNSUPPORTED_ATTACHMENT_TYPE = "unsupported_attachment_type"
UNSUPPORTED_RESOURCE_CAPABILITY = "unsupported_resource_capability"
ACTIVE_RUN_LIMIT = "active_run_limit"
OWNER_DAILY_TOKEN_LIMIT_EXCEEDED = "owner_daily_token_limit"  # noqa: S105 - LLM token budget key, not a secret
SESSION_BUSY = "session_busy"

#: What a caller who holds as many Answers in progress as the `active_answer_runs` policy lets
#: them is told, on every surface. It states no number: the Web localizes it as it stands.
ACTIVE_RUN_LIMIT_MESSAGE = (
    "You have as many answers in progress as you may run at once. "
    "Wait for one to finish or stop one, then try again."
)

#: What a caller whose rolling 24-hour token spend reached the `owner_daily_token_limit` policy
#: is told, on every surface.
OWNER_DAILY_TOKEN_LIMIT_MESSAGE = (
    "You have reached your daily token limit for answers. "  # noqa: S105 - LLM token budget copy
    "Wait for the rolling 24-hour window to clear, then try again."
)

#: What a caller is told when this answer lost the Session's agent lane to another answer. It is
#: truthful about the retry: the work did not run, and sending again while the other answer works
#: reaches the queue instead of a second competing Run.
SESSION_BUSY_MESSAGE = (
    "Another answer in this conversation was using the agent lane. This answer did not run. "
    "Retry; if the other answer is still working, send this message again and it will be "
    "queued after that answer."
)

_IMAGES_NOT_SUPPORTED_MARKER = "[images_not_supported_by_model]"


class AnswerImageError(RunInputError):
    """Answer-image request rejected at the capability/transport boundary.

    Carries a stable ``error_kind`` from the answer-image taxonomy so every
    surface surfaces the same machine-readable classification.
    """

    def __init__(self, message: str, *, error_kind: str) -> None:
        super().__init__(public_message=message, error_kind=error_kind)


class CurrentImagePayloadError(AnswerImageError):
    """Explicit user images cannot fit the configured answer transport."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_kind=CURRENT_IMAGE_LIMIT_EXCEEDED)


class UnsupportedResourceCapabilityError(RunInputError):
    """A prepared resource needs a capability the answering model does not have."""

    def __init__(self) -> None:
        super().__init__(
            "This request needs a resource capability the answering model does not have.",
            error_kind=UNSUPPORTED_RESOURCE_CAPABILITY,
        )


class AnswerResourceAdmissionError(RunInputError):
    """A caller resource violates the safe Answer admission contract."""

    def __init__(self) -> None:
        super().__init__(
            "An answer attachment or link could not be admitted safely.",
            error_kind=ANSWER_RESOURCE_INVALID,
        )


class UnsupportedAttachmentTypeError(RunInputError):
    """An uploaded attachment is of a type no Answer Run can read.

    ``attachment_type`` is a sanitized label (a file extension or a media type), or
    ``None`` when the upload names neither, and the message lists the types a Run
    does read so the caller can act on it.
    """

    def __init__(self, attachment_type: str | None, readable: tuple[str, ...]) -> None:
        named = (
            f"Attachment type {attachment_type}"
            if attachment_type is not None
            else "An attachment without a file type"
        )
        super().__init__(
            f"{named} cannot be read by an answer. "
            f"Attach an image, a text file, or a file of type: {', '.join(readable)}.",
            error_kind=UNSUPPORTED_ATTACHMENT_TYPE,
        )
        self.attachment_type = attachment_type


def classify_answer_error(exc: BaseException) -> str:
    """Map an answer-stream failure to a stable answer error kind."""
    if isinstance(exc, RunInputError | InvalidToolConfigurationError):
        return exc.error_kind
    if _IMAGES_NOT_SUPPORTED_MARKER in str(exc):
        return CURRENT_IMAGES_UNSUPPORTED
    return ANSWER_STREAM_FAILED


def public_answer_failure(exc: BaseException) -> tuple[str, str]:
    """The stable kind and the client-safe message an Answer that failed is reported as.

    Caller input and server composition carry their own words; a rejected reasoning control is
    named; everything else says only that the run failed, since what a provider or a store said
    is for the operator's logs and no client's screen.
    """
    message = (
        exc.public_message
        if isinstance(exc, RunInputError | InvalidToolConfigurationError) and exc.public_message
        else reasoning_control_rejection_message(exc) or "Answer run failed."
    )
    return classify_answer_error(exc), message


__all__ = [
    "ACTIVE_RUN_LIMIT",
    "ACTIVE_RUN_LIMIT_MESSAGE",
    "OWNER_DAILY_TOKEN_LIMIT_EXCEEDED",
    "OWNER_DAILY_TOKEN_LIMIT_MESSAGE",
    "ANSWER_COMPACTION_FAILED",
    "ANSWER_COMPACTION_FAILED_MESSAGE",
    "ANSWER_CONTEXT_OVERFLOW",
    "ANSWER_CONTEXT_OVERFLOW_MESSAGE",
    "ANSWER_IMAGE_CAPABILITY_UNKNOWN",
    "ANSWER_INPUT_OVERFLOW",
    "ANSWER_OUTPUT_TRUNCATED",
    "ANSWER_OUTPUT_TRUNCATED_MESSAGE",
    "ANSWER_STREAM_FAILED",
    "ANSWER_RESOURCE_INVALID",
    "CURRENT_IMAGES_UNSUPPORTED",
    "CURRENT_IMAGE_LIMIT_EXCEEDED",
    "INVALID_TOOL_CONFIGURATION",
    "PROVIDER_REQUEST_REJECTED",
    "UNSUPPORTED_ATTACHMENT_TYPE",
    "UNSUPPORTED_RESOURCE_CAPABILITY",
    "SESSION_BUSY",
    "SESSION_BUSY_MESSAGE",
    "AnswerImageError",
    "AnswerResourceAdmissionError",
    "CurrentImagePayloadError",
    "UnsupportedAttachmentTypeError",
    "UnsupportedResourceCapabilityError",
    "classify_answer_error",
    "public_answer_failure",
]
