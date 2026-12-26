# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Web localizes only error kinds the server can send.

`frontend/lib/run-errors.ts` keys localized copy by the error kind a Run stores
or an Answer submission is rejected with, with the server message as its English
source. A key the server never sends is dead copy, and a case slip silently
falls back to English, so the keys and their English sources are locked to the
server vocabulary here.
"""

import ast
import re
from pathlib import Path

import dlightrag
from dlightrag.application.answer import errors as answer_errors
from dlightrag.application.answer import image_capability
from dlightrag.application.answer.errors import (
    AnswerResourceAdmissionError,
    UnsupportedResourceCapabilityError,
)
from dlightrag.engine.agent.run.errors import InvalidToolConfigurationError
from tests.support.source_tree import python_files, syntax_tree

_ROOT = Path(__file__).resolve().parents[2]
_RUN_ERRORS = _ROOT / "frontend/lib/run-errors.ts"
_INTERFACES = _ROOT / "docs/interfaces.md"


def _frontend_copy() -> dict[str, str]:
    source = _RUN_ERRORS.read_text(encoding="utf-8")
    match = re.search(r"RUN_ERROR_KIND_COPY[^{]*\{(.*?)\n\};", source, re.S)
    assert match is not None, "RUN_ERROR_KIND_COPY catalog missing"
    keys = re.findall(r"^\s*(\w+):", match.group(1), re.M)
    entries = re.findall(r"(\w+):((?:\s*\+?\s*'[^']*')+),", match.group(1))
    copy = {key: "".join(re.findall(r"'([^']*)'", value)) for key, value in entries}
    assert keys and sorted(copy) == sorted(keys), "an entry's copy could not be parsed"
    return copy


def _server_kinds() -> set[str]:
    return {
        value
        for name, value in vars(answer_errors).items()
        if name in answer_errors.__all__
        and name.isupper()
        and not name.endswith("_MESSAGE")
        and isinstance(value, str)
    }


def test_every_localized_kind_is_one_the_server_sends() -> None:
    unknown = set(_frontend_copy()) - _server_kinds()

    assert unknown == set()


def test_localized_sources_are_the_server_messages_verbatim() -> None:
    copy = _frontend_copy()
    expected = {
        answer_errors.UNSUPPORTED_RESOURCE_CAPABILITY: (
            UnsupportedResourceCapabilityError().public_message
        ),
        answer_errors.ANSWER_RESOURCE_INVALID: AnswerResourceAdmissionError().public_message,
        answer_errors.INVALID_TOOL_CONFIGURATION: InvalidToolConfigurationError(
            ("read",)
        ).public_message,
        # The image kinds' public messages carry a bracketed marker the copy omits.
        answer_errors.ANSWER_IMAGE_CAPABILITY_UNKNOWN: image_capability._ERROR_CAPABILITY_UNKNOWN,
        answer_errors.CURRENT_IMAGES_UNSUPPORTED: image_capability._ERROR_IMAGES_NOT_SUPPORTED,
        # The caller's own limit of Answers in progress: refused at admission, in these words.
        answer_errors.ACTIVE_RUN_LIMIT: answer_errors.ACTIVE_RUN_LIMIT_MESSAGE,
        # The caller's rolling 24-hour Answer token budget: refused at admission, in these words.
        answer_errors.OWNER_DAILY_TOKEN_LIMIT_EXCEEDED: (
            answer_errors.OWNER_DAILY_TOKEN_LIMIT_MESSAGE
        ),
        # A lost agent lane: the answer did not run, and its retry is stated in the copy.
        answer_errors.SESSION_BUSY: answer_errors.SESSION_BUSY_MESSAGE,
        # A conversation that no longer fits the model, found by the provider or after a
        # compaction that failed: each says so in static words.
        answer_errors.ANSWER_CONTEXT_OVERFLOW: answer_errors.ANSWER_CONTEXT_OVERFLOW_MESSAGE,
        answer_errors.ANSWER_COMPACTION_FAILED: answer_errors.ANSWER_COMPACTION_FAILED_MESSAGE,
        # A turn the model's output limit ended before it wrote anything.
        answer_errors.ANSWER_OUTPUT_TRUNCATED: answer_errors.ANSWER_OUTPUT_TRUNCATED_MESSAGE,
    }

    assert set(copy) == set(expected)
    assert {kind: copy.get(kind) for kind in expected} == expected


_KIND = re.compile(r"[a-z]+(_[a-z]+)*")
_PACKAGE = Path(dlightrag.__file__).resolve().parent


def _callee(node: ast.Call) -> str:
    function = node.func
    if isinstance(function, ast.Name):
        return function.id
    return function.attr if isinstance(function, ast.Attribute) else ""


def _kinds_written_in_code() -> set[str]:
    """Every kind the source names as a string where a Run fails, a request is refused or an HTTP
    error is answered: an ``error_kind`` keyword, and the first argument of the errors that end a
    Run or a Corpus Mutation."""
    ends_a_run = {"RunExecutionError", "DependencyRetriesExhausted", "Failed"}
    kinds: set[str] = set()
    for path in python_files(_PACKAGE):
        for node in ast.walk(syntax_tree(path)):
            if not isinstance(node, ast.Call):
                continue
            named = [
                keyword.value
                for keyword in node.keywords
                if keyword.arg in {"error_kind", "terminal_error_kind"}
            ]
            if _callee(node) in ends_a_run and node.args:
                named.append(node.args[0])
            kinds.update(
                value.value
                for value in named
                if isinstance(value, ast.Constant) and isinstance(value.value, str)
            )
    return kinds


def test_every_kind_the_server_sends_is_lower_snake_case() -> None:
    """A kind is compared exactly, and one spelling serves a client, the Web's copy and telemetry:
    there is no second one to remember (the Answer taxonomy's kinds were upper case until then)."""
    written = _kinds_written_in_code()
    # The scan sees the code: kinds that are raised in places the taxonomy does not list.
    assert {"run_execution_failed", "fork_point_missing", "workspace_integrity_error"} <= written

    for kind in sorted(_server_kinds() | written):
        assert _KIND.fullmatch(kind), f"{kind!r} is not lower snake case"
    # The taxonomy lists the three that no input rejection or Answer failure explains: a refusal
    # by a limit, a lost lane, and a fault of the server's own composition.
    assert {"active_run_limit", "session_busy", "invalid_tool_configuration"} <= _server_kinds()


def test_the_interfaces_document_spells_every_kind_as_the_server_does() -> None:
    """Kinds are compared exactly, case included, so a document that spells one another way sends
    a client to a string the server never sends (as `unsupported_resource_capability` once did)."""
    document = (_INTERFACES).read_text(encoding="utf-8")

    for kind in _server_kinds():
        assert f"`{kind}`" in document, f"docs/interfaces.md never writes `{kind}`"
    # Nor does the section of the kinds write one in the spelling the taxonomy used to have.
    section = document[
        document.index("Stable answer error kinds") : document.index("Internal exception text")
    ]
    assert re.findall(r"`[A-Z]+(?:_[A-Z]+)+`", section) == []
