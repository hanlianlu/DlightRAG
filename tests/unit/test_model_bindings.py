# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Model Bindings document: what it refuses, and the revision it is."""

import hashlib
import json
from typing import Any

import pytest
from pydantic import ValidationError

from dlightrag.application.model_connections.bindings import (
    ChatAssignment,
    EmbeddingAssignment,
    ModelBindings,
    ModelBindingsSchemaError,
)
from dlightrag.application.model_connections.uses import MAX_MODEL_CHARS
from dlightrag.engine.ai.settings import EmbeddingSettings, ModelSettings
from tests.support.model_connections import bindings_document

CHAT, VOYAGE, EXA = (f"5f0d6f4e-8c0d-4a38-9b0e-3a1f2c0c9c{n}" for n in (11, 12, 13))


def document() -> dict[str, Any]:
    return bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA)


def test_a_revision_is_the_same_whichever_way_the_same_bindings_are_written() -> None:
    terse = ModelBindings.model_validate(document())
    spelled_out = document()
    default = spelled_out["chat"]["default"]
    default.update(api_family="chat_completion", timeout=240.0, max_retries=3, model_kwargs={})
    spelled_out = dict(reversed(spelled_out.items()))

    verbose = ModelBindings.model_validate(spelled_out)

    assert verbose.revision == terse.revision
    assert ModelBindings.from_stored(terse.revision, terse.canonical_json()) == terse
    # The revision states every option, so a default that moves later cannot move its meaning.
    assert '"timeout":240.0' in terse.canonical_json()


def test_a_whole_number_is_one_value_in_the_options_however_it_is_written() -> None:
    def bindings(options: Any, *, agentic: bool = False) -> ModelBindings:
        stated = document()
        stated["chat"]["default"]["agentic_model_kwargs" if agentic else "model_kwargs"] = options
        return ModelBindings.model_validate(stated)

    as_float = {"top_p": 1.0, "stop": [2.0, {"n": 3.0, "p": 0.5}], "big": 9007199254740991.0}
    as_int = {"top_p": 1, "stop": [2, {"n": 3, "p": 0.5}], "big": 2**53 - 1}

    # A browser writes 1 for 1.0, so the two are one revision, in either options field.
    assert bindings(as_float).revision == bindings(as_int).revision
    assert bindings(as_float, agentic=True).revision == bindings(as_int, agentic=True).revision
    assert bindings({"top_p": 1.0}).revision == bindings({"top_p": 1}).revision
    canonical = bindings(as_float)
    stored = json.loads(canonical.canonical_json())["chat"]["default"]["model_kwargs"]
    # Only a whole number changes; a fraction stays a float, and the stored text reads back as the revision.
    assert stored == as_int and isinstance(stored["stop"][1]["p"], float)
    assert all(type(value) is int for value in (stored["top_p"], stored["stop"][0], stored["big"]))
    assert ModelBindings.from_stored(canonical.revision, canonical.canonical_json()) == canonical
    assert bindings({"top_p": 0.5}).revision != bindings({"top_p": 1}).revision
    # Past the integers a browser holds exactly it writes an exponent, so such a number stays a float.
    huge = json.loads(bindings({"big": 1e300}).canonical_json())["chat"]["default"]["model_kwargs"]
    assert type(huge["big"]) is float
    with pytest.raises(ValidationError, match="finite"):
        bindings({"stop": [1.0, {"n": float("nan")}]})


def test_a_revision_that_is_not_what_it_names_is_refused_when_read_back() -> None:
    bindings = ModelBindings.model_validate(document())
    other = document()
    other["chat"]["default"]["model"] = "another"

    with pytest.raises(ModelBindingsSchemaError, match="does not match its text"):
        ModelBindings.from_stored(
            bindings.revision, ModelBindings.model_validate(other).canonical_json()
        )


@pytest.mark.parametrize("model", ["", "m" * (MAX_MODEL_CHARS + 1)])
@pytest.mark.parametrize(
    "place",
    [
        lambda d: d["chat"]["default"],
        lambda d: d["chat"]["roles"]["extract"],
        lambda d: d["embedding"],
        lambda d: d["rerank"],
    ],
)
def test_a_model_name_the_uses_cannot_take_is_refused_by_the_document_not_by_its_uses(
    place: Any, model: str
) -> None:
    """A document that validates is one whose every use can be built: none raises afterwards."""
    bad = document()
    place(bad)["model"] = model

    with pytest.raises(ValidationError, match="model"):
        ModelBindings.model_validate(bad)
    ModelBindings.model_validate(document()).bound_uses()


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (lambda d: d["chat"]["default"].update(api_key="sk-leak-1234"), "api_key"),
        (lambda d: d["chat"]["default"].update(base_url="https://x.example"), "base_url"),
        (lambda d: d["chat"]["default"].update(tempratur=0.1), "tempratur"),
        (
            lambda d: d["chat"]["default"].update(model_kwargs={"extra_body": {"api_key": "sk-1"}}),
            "names a secret",
        ),
        (
            lambda d: d["chat"]["default"].update(api_family="response", provider="gemini"),
            "requires the openai provider",
        ),
        (
            lambda d: d["chat"]["default"].update(
                agentic_model_kwargs={"extra_headers": {"x": "y"}}
            ),
            "request headers belong in the Connection",
        ),
        (lambda d: d["chat"]["default"].update(timeout=float("inf")), "finite"),
        (lambda d: d["chat"]["default"].update(model_kwargs={"x": [float("nan")]}), "finite"),
        (lambda d: d["chat"]["default"].pop("provider"), "provider must be stated"),
        (lambda d: d["embedding"].pop("dim"), "dim must be stated"),
        (lambda d: d["chat"]["roles"].pop("vlm"), "vlm"),
        (lambda d: d["chat"]["roles"].update(vlm=None), "vlm"),
        (lambda d: d["rerank"].update(strategy="chat_llm_reranker"), "scorer"),
        (lambda d: d["web"]["search"].append({"adapter": "exa", "connection": CHAT}), "once"),
        # The browser holds no key and reads pages: an extract provider, never a search one.
        (lambda d: d["web"]["search"].append({"adapter": "browser"}), "web.search"),
    ],
)
def test_a_document_the_engine_or_the_schema_refuses_is_refused_naming_the_field(
    edit: Any, reason: str
) -> None:
    broken = document()
    edit(broken)

    with pytest.raises(ValidationError, match=reason) as refused:
        ModelBindings.model_validate(broken)

    assert "sk-leak-1234" not in str(refused.value)


def test_a_role_that_is_neither_an_assignment_nor_inherit_is_refused_once_and_plainly() -> None:
    broken = document()
    broken["chat"]["roles"]["vlm"] = 5

    with pytest.raises(ValidationError) as refused:
        ModelBindings.model_validate(broken)

    (error,) = refused.value.errors(include_input=False)
    assert error["loc"] == ("chat", "roles", "vlm")
    assert 'a complete assignment, or "inherit"' in error["msg"]


def test_a_stored_revision_is_the_text_that_was_published_and_a_later_default_fills_what_it_lacks() -> (
    None
):
    published = json.loads(ModelBindings.model_validate(document()).canonical_json())
    del published["chat"]["default"]["timeout"]  # an option a later release added, with a default
    text = json.dumps(published, sort_keys=True, separators=(",", ":"))
    revision = f"sha256:{hashlib.sha256(text.encode()).hexdigest()}"

    read = ModelBindings.from_stored(revision, text)

    assert read.chat.default.timeout == 240.0


def test_a_reranker_that_is_off_needs_no_wire_and_is_never_called() -> None:
    off = document()
    off["rerank"] = {"enabled": False, "strategy": "chat_llm_reranker"}

    bindings = ModelBindings.model_validate(off)

    assert "rerank" not in [use.where for use in bindings.bound_uses()]


def test_a_count_is_not_a_secret_though_its_name_holds_token() -> None:
    counted = document()
    counted["chat"]["default"]["model_kwargs"] = {"max_tokens": 64}

    bindings = ModelBindings.model_validate(counted)

    assert bindings.chat.default.model_kwargs == {"max_tokens": 64}


def test_an_assignment_carries_every_option_of_the_engine_settings_but_what_a_connection_holds() -> (
    None
):
    held = {"api_key", "base_url", "request_headers", "connection_id"}

    assert (
        set(ChatAssignment.model_fields) - {"connection"} == set(ModelSettings.model_fields) - held
    )
    assert (
        set(EmbeddingAssignment.model_fields) - {"connection"}
        == set(EmbeddingSettings.model_fields) - held
    )


def test_a_role_that_inherits_runs_on_the_default_and_every_call_is_listed_once_per_place() -> None:
    bindings = ModelBindings.model_validate(document())

    assert bindings.chat_assignment("keyword") is bindings.chat.default
    assert bindings.chat_assignment("extract").structured_output == "json_object"
    assert [use.where for use in bindings.bound_uses()] == [
        "chat.default",
        "chat.roles.extract",
        "embedding",
        "rerank",
        "web.search[0]",
        "web.extract[0]",
    ]
    assert bindings.connection_ids() == (CHAT, VOYAGE, EXA)


def test_a_gemini_assignment_states_the_wire_gemini_has() -> None:
    gemini = document()
    gemini["chat"]["default"].update(provider="gemini", model="gemini-test")

    assert ModelBindings.model_validate(gemini).chat.default.api_family == "interactions"
