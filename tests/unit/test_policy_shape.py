# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The shape of a policy's document, as the administrator's page draws its form from it.

The shape is derived from the model that validates the document, never written beside it, so these tests
hold two things: what a form is told of each kind of field the models use, and that every registered policy
can be read in both languages and drawn without falling back to hand-written JSON.
"""

import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from dlightrag.application.policies.service import (
    POLICIES,
    Policy,
    PolicyWords,
)
from dlightrag.application.policies.shape import (
    FIELD_KEYS,
    LOCALES,
    VOCABULARY,
    describe_document,
)
from dlightrag.application.policies.targeted import Targeted


class _Everything(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    switch: bool = Field(default=True, title="Switch", description="Turns it on.")
    days: int = Field(default=30, ge=1, le=3650, title="Days", description="How many.")
    ratio: float = Field(default=0.5, gt=0, le=0.1)
    name: str = Field(default="", max_length=256)
    mode: Literal["open", "allowlist"] = "open"
    limit: Annotated[int, Field(ge=1)] | None = None
    names: list[str] = Field(default_factory=list, max_length=5)
    anything: dict[str, int] = Field(default_factory=dict)


def _field(shape: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in shape["fields"] if item["name"] == name)


def test_each_kind_of_field_is_described_with_the_bounds_its_model_states() -> None:
    shape = describe_document(_Everything, targeted=False, locale="en")

    assert shape["kind"] == "object"
    assert _field(shape, "switch")["shape"] == {"kind": "boolean"}
    assert _field(shape, "days")["shape"] == {"kind": "integer", "minimum": 1, "maximum": 3650}
    assert _field(shape, "ratio")["shape"] == {
        "kind": "number",
        "exclusive_minimum": 0,
        "maximum": 0.1,
    }
    assert _field(shape, "name")["shape"] == {"kind": "string", "max_length": 256}
    assert _field(shape, "mode")["shape"] == {"kind": "choice", "options": ["open", "allowlist"]}
    assert _field(shape, "limit")["shape"] == {
        "kind": "nullable",
        "of": {"kind": "integer", "minimum": 1},
    }
    assert _field(shape, "names")["shape"] == {
        "kind": "list",
        "item": {"kind": "string"},
        "max_items": 5,
    }


def test_a_field_carries_its_title_description_and_default_from_the_model() -> None:
    days = _field(describe_document(_Everything, targeted=False, locale="en"), "days")

    assert (days["title"], days["description"], days["default"]) == ("Days", "How many.", 30)
    assert "required" not in days, (
        "nothing draws a required marker: every field of a policy has a default"
    )
    # A field the model gives no title is still drawn: by the one pydantic makes of its name.
    untitled = _field(describe_document(_Everything, targeted=False, locale="en"), "name")
    assert untitled["title"] == "Name"


def test_what_no_form_field_draws_falls_back_to_json_and_the_rest_of_the_document_does_not() -> (
    None
):
    shape = describe_document(_Everything, targeted=False, locale="en")

    assert _field(shape, "anything")["shape"] == {"kind": "json"}
    assert _field(shape, "days")["shape"]["kind"] == "integer"


def test_a_targeted_document_is_a_value_and_the_bounds_of_its_rules() -> None:
    shape = describe_document(Targeted[bool], targeted=True, locale="en")

    assert shape == {
        "kind": "targeted",
        "value": {"kind": "boolean"},
        "max_rules": 100,
        "claim_max_length": 64,
        "match_max_length": 256,
    }


def test_a_model_that_writes_chinese_words_is_read_in_them_and_otherwise_in_english() -> None:
    class Written(BaseModel):
        days: int = Field(
            default=1,
            title="Days",
            description="How many.",
            json_schema_extra={"title_zh": "天数", "description_zh": "多少天。"},
        )
        plain: int = Field(default=1, title="Plain")

    zh = describe_document(Written, targeted=False, locale="zh")

    assert (_field(zh, "days")["title"], _field(zh, "days")["description"]) == ("天数", "多少天。")
    assert _field(zh, "plain")["title"] == "Plain", "no Chinese written: the English, not nothing"


def test_a_policy_must_be_worded_in_every_language_the_web_speaks() -> None:
    english_only = {"en": PolicyWords("Title", "What it decides.")}

    with pytest.raises(ValueError, match="needs words for exactly"):
        Policy("bad", _Everything, _Everything(), english_only)


@pytest.mark.parametrize("key", list(POLICIES))
def test_every_registered_policy_is_worded_and_drawn_in_both_languages(key: str) -> None:
    policy = POLICIES[key]

    for locale in LOCALES:
        words = policy.words[locale]
        assert words.title.strip()
        assert words.description.strip()
        shape = describe_document(policy.document, targeted=policy.targeted, locale=locale)
        assert shape["kind"] == ("targeted" if policy.targeted else "object")

    english = describe_document(policy.document, targeted=policy.targeted, locale="en")
    chinese = describe_document(policy.document, targeted=policy.targeted, locale="zh")
    assert policy.words["en"].title != policy.words["zh"].title
    if not policy.targeted:
        for en_field, zh_field in zip(english["fields"], chinese["fields"], strict=True):
            assert zh_field["title"] != en_field["title"], (
                f"{key}.{en_field['name']} has no Chinese title"
            )
            assert zh_field["description"] != en_field["description"], (
                f"{key}.{en_field['name']} has no Chinese description"
            )
            assert zh_field["shape"]["kind"] != "json", (
                f"{key}.{en_field['name']} has no form field"
            )


def test_a_value_a_policy_holds_is_never_drawn_as_json() -> None:
    for policy in POLICIES.values():
        shape = describe_document(policy.document, targeted=policy.targeted, locale="en")
        value = shape["value"] if policy.targeted else shape
        assert "json" not in repr(value), f"{policy.key} falls back to hand-written JSON"


def test_the_default_a_policy_reports_is_the_one_its_model_validates() -> None:
    for policy in POLICIES.values():
        assert (
            policy.document.model_validate(policy.initial.model_dump(mode="json")) == policy.initial
        )


def test_a_value_that_may_be_nothing_carries_the_policys_own_word_for_it() -> None:
    plain = describe_document(Targeted[int | None], targeted=True, locale="en")
    worded = describe_document(Targeted[int | None], targeted=True, locale="en", nothing="no limit")

    assert plain["value"] == {"kind": "nullable", "of": {"kind": "integer"}}
    assert worded["value"] == {
        "kind": "nullable",
        "of": {"kind": "integer"},
        "none_label": "no limit",
    }


def _sentences(text: str) -> set[str]:
    return {
        part.strip(" .。").lower()
        for part in re.split(r"(?<=[.。])\s*", text)
        if part.strip(" .。")
    }


@pytest.mark.parametrize("key", list(POLICIES))
def test_each_text_of_a_policy_says_its_own_thing_and_none_repeats_another(key: str) -> None:
    """The title and description say what the policy is, a field says what its value counts, the consequence says
    what a change does to what is there: none is long enough to be two of them, and none repeats a sentence of another."""
    policy = POLICIES[key]
    for locale in LOCALES:
        words = policy.words[locale]
        assert len(words.description) <= 400, (
            f"{key} ({locale}): a description is two or three sentences"
        )
        taken = _sentences(words.description)
        if words.consequence:
            assert not taken & _sentences(words.consequence), (
                f"{key} ({locale}): the consequence repeats the description"
            )
        shape = describe_document(policy.document, targeted=policy.targeted, locale=locale)
        if policy.targeted:
            continue
        for field in shape["fields"]:
            said = _sentences(field["description"])
            assert len(field["description"]) <= 200, (
                f"{key}.{field['name']} ({locale}): a field says what its value counts"
            )
            assert not said & taken, (
                f"{key}.{field['name']} ({locale}): the field repeats the description"
            )
            if words.consequence:
                assert not said & _sentences(words.consequence), (
                    f"{key}.{field['name']} ({locale}): the field repeats the consequence"
                )


def test_only_the_policy_that_has_a_word_for_nothing_says_one() -> None:
    worded = {
        key: policy.words["en"].nothing
        for key, policy in POLICIES.items()
        if policy.words["en"].nothing
    }

    assert worded == {
        "active_answer_runs": "no limit",
        "owner_daily_token_limit": "no limit",
    }
    assert POLICIES["active_answer_runs"].words["zh"].nothing == "不限"
    assert POLICIES["owner_daily_token_limit"].words["zh"].nothing == "不限"


# ---------------------------------------------------------------------------
# The vocabulary is one list, held by a test on each side
# ---------------------------------------------------------------------------

SNAPSHOT = Path(__file__).resolve().parents[2] / "frontend" / "api" / "policy-shape-vocabulary.json"


def _kinds_and_keys(shape: dict[str, Any]) -> list[tuple[str, frozenset[str]]]:
    """Every shape in a description, with the keys it carries beside ``kind``."""
    found = [(shape["kind"], frozenset(shape) - {"kind"})]
    for key in ("value", "of", "item"):
        if isinstance(shape.get(key), dict):
            found += _kinds_and_keys(shape[key])
    for item in shape.get("fields", ()):
        assert frozenset(item) == frozenset(FIELD_KEYS), (
            "a field carries exactly the keys the page reads"
        )
        found += _kinds_and_keys(item["shape"])
    return found


def test_a_description_uses_only_the_kinds_and_keys_of_the_vocabulary() -> None:
    shapes = [describe_document(_Everything, targeted=False, locale="en")]
    shapes.append(describe_document(Targeted[bool], targeted=True, locale="en"))
    shapes += [
        describe_document(policy.document, targeted=policy.targeted, locale="en")
        for policy in POLICIES.values()
    ]

    used: set[str] = set()
    for shape in shapes:
        for kind, keys in _kinds_and_keys(shape):
            used.add(kind)
            assert kind in VOCABULARY, f"{kind} is not in the vocabulary"
            assert keys <= set(VOCABULARY[kind]), (
                f"{kind} carries {sorted(keys - set(VOCABULARY[kind]))}"
            )
    # Every kind of the vocabulary is one a real description has: it lists nothing nothing draws.
    assert used == set(VOCABULARY)


def test_the_vocabulary_the_page_is_held_to_is_the_one_the_server_writes() -> None:
    """``frontend/api/policy-shape-vocabulary.json`` is this vocabulary; the page's own test reads it and holds the
    schema it parses a shape with to the same kinds and keys. Regenerate it after changing ``VOCABULARY`` with
    ``uv run python -m dlightrag.application.policies.shape > frontend/api/policy-shape-vocabulary.json``."""
    written = json.loads(SNAPSHOT.read_text(encoding="utf-8"))

    assert written == {
        "kinds": {kind: list(keys) for kind, keys in VOCABULARY.items()},
        "field": list(FIELD_KEYS),
    }
