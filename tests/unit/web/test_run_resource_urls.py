# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A conversation addresses stored answer images on its own origin, and loads no other site's."""

import pytest

from dlightrag.adapters.http.browser.presentation import build_answer_presentation
from dlightrag.adapters.http.browser.run_resources import image_rewrites, run_resource_url
from dlightrag.adapters.http.browser.safe_html import sanitize_html_fragment

RUN_ID = "019893f4-0000-7000-8000-000000000001"
STORED = "https://public6.wolframalpha.com/files/GIF_thz351wxmi.gif"


def test_a_resource_address_quotes_the_ids_it_carries() -> None:
    assert run_resource_url(RUN_ID, "res-abc") == f"/web/api/runs/{RUN_ID}/resources/res-abc"
    assert (
        run_resource_url(RUN_ID, "attachment-occurrence:019893f4-0000-7000-8000-0000000000ff:1")
        == f"/web/api/runs/{RUN_ID}/resources/attachment-occurrence%3A019893f4-0000-7000-8000-0000000000ff%3A1"
    )


def test_each_stored_source_url_is_addressed_by_its_own_identity() -> None:
    rewrites = image_rewrites(
        RUN_ID,
        {
            "HTTPS://Public6.WolframAlpha.com/files/GIF_thz351wxmi.gif#frag": "res-1",
            "": "res-ignored",
        },
    )

    assert rewrites == {STORED: f"/web/api/runs/{RUN_ID}/resources/res-1"}


def _answer_html(answer: str, rewrites: dict[str, str] | None = None) -> str:
    presentation = build_answer_presentation(
        answer=answer, sources=[], evidence_images=[], image_rewrites=rewrites or {}
    )
    return presentation.parts[0].html or ""


def test_a_stored_image_loads_from_this_site_and_a_link_to_its_source_is_left_alone() -> None:
    html = _answer_html(
        f"![图]({STORED}) [来源]({STORED})", image_rewrites(RUN_ID, {STORED: "res-1"})
    )

    assert f'<img src="/web/api/runs/{RUN_ID}/resources/res-1" alt="图">' in html
    assert f'<a href="{STORED}" target="_blank" rel="noopener noreferrer">来源</a>' in html


def test_an_image_from_another_site_becomes_a_link_to_it() -> None:
    url = "https://attacker.example/p.png?d=SECRET&e=1"
    link = (
        '<a href="https://attacker.example/p.png?d=SECRET&amp;e=1" class="answer-image-link" '
        'target="_blank" rel="noopener noreferrer">'
    )

    assert _answer_html(f"![chart]({url})").strip() == f"<p>{link}chart</a></p>"
    assert _answer_html(f"![]({url})").strip() == f"<p>{link}attacker.example</a></p>"


def test_inside_a_link_only_the_images_name_stays() -> None:
    html = _answer_html("[![badge](https://img.example/b.svg)](https://example.com/page)")

    assert html.strip() == (
        '<p><a href="https://example.com/page" target="_blank" rel="noopener noreferrer">'
        "badge</a></p>"
    )


@pytest.mark.parametrize(
    "source",
    [
        "//attacker.example/p.png",
        "/\\attacker.example/p.png",
        "/\t/attacker.example/p.png",
        "HTTP://attacker.example/p.png",
    ],
)
def test_no_spelling_of_an_outside_address_stays_an_image(source: str) -> None:
    html = sanitize_html_fragment(f'<p><img src="{source}" alt="x"></p>')

    assert "<img" not in html
    assert 'class="answer-image-link"' in html


@pytest.mark.parametrize("source", ["data:image/png;base64,AAAA", "/web/api/runs/x/resources/y"])
def test_data_images_and_own_site_paths_stay(source: str) -> None:
    html = f'<p><img src="{source}" alt="x"></p>'

    assert sanitize_html_fragment(html) == html


@pytest.mark.parametrize("source", ["blob:https://attacker.example/1", "data:text/html,x", "p.png"])
def test_a_source_that_is_neither_is_dropped_and_the_alt_text_stays(source: str) -> None:
    assert sanitize_html_fragment(f'<p><img src="{source}" alt="x"></p>') == '<p><img alt="x"></p>'
