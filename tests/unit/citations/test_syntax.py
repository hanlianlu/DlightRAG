"""Citation syntax belongs to the answer grammar, with exact source edits."""

import pytest

from dlightrag.application.answer.highlight_extraction import extract_all_citing_sentences
from dlightrag.engine.evidence.citations.finalization import finalize_answer
from dlightrag.engine.evidence.citations.syntax import parse_citations


@pytest.mark.parametrize(
    "text",
    [
        "`values[1]`",
        "```python\nvalues[1]\n## References\nkeep()\n```\nAfter.",
        "[官网][1]\n\n[1]: https://example.com",
        "[name [1]](artifact:report[2].md)",
        "![alt [1]](https://example.com/image.png)",
        r"Escaped \[1] and &#91;2] and $x[3]$ and \(x[4]\).",
        "Body.\n\n## References\nOrdinary prose.\n\n## Appendix\nKeep this too.",
    ],
)
def test_finalization_preserves_non_citation_syntax_exactly(text: str) -> None:
    assert finalize_answer(text, {}).answer == text
    assert extract_all_citing_sentences(text) == {}


@pytest.mark.parametrize(
    "text",
    [
        "Claim [1].",
        "> - Claim [1].\n>   Other [2].",
        "# Title [1] #\n\nHeading [2]\n===",
        "| A | B |\n|---|---|\n| [1] \\| x | **[1]** [2] |",
        "> - | A | B |\r\n>   |---|---|\r\n>   | [1] \\| [2] | `code[9]` |",
        "1. 1 [1]\n\n   Continuation [2].",
        "Claim [1].\r\n\r\nClaim [2].\x00",
    ],
)
def test_source_spans_target_exact_markers_and_preserve_surroundings(text: str) -> None:
    document = parse_citations(text)
    assert document.citations
    for citation in document.citations:
        assert text[citation.start : citation.end] == citation.marker
    assert document.rewrite(lambda citation: citation.marker) == text
    assert document.rewrite(lambda _: "") == text.replace("[1]", "").replace("[2]", "")


def test_many_escaped_pipes_keep_exact_cell_positions() -> None:
    text = "| A | B |\n|---|---|\n| " + "word \\| " * 4096 + "[1] | [2] |"
    document = parse_citations(text)
    assert [citation.marker for citation in document.citations] == ["[1]", "[2]"]
    assert document.rewrite(lambda _: "") == text.replace("[1]", "").replace("[2]", "")


def test_real_reference_links_win_over_citation_shaped_labels() -> None:
    text = "Claim [1]. [official][2] [3-1].\n\n[1]: https://one.test\n[2]: https://two.test"
    assert [citation.marker for citation in parse_citations(text).citations] == ["[3-1]"]


def test_adjacent_citations_remain_distinct_without_reference_definitions() -> None:
    assert [c.marker for c in parse_citations("Claim [1-1][2-1].").citations] == [
        "[1-1]",
        "[2-1]",
    ]


def test_highlighting_only_collects_real_citing_sentences() -> None:
    result = extract_all_citing_sentences(
        "`code[2]`\n\nClaim [1-1].\n\n[x][3]\n\n[3]: https://x.test"
    )
    assert result == {"1-1": ["Claim [1-1]."]}


def test_unterminated_empty_quoted_table_row_is_safe_on_all_surfaces() -> None:
    from dlightrag.adapters.http.browser.presentation import render_answer_html
    from dlightrag.engine.evidence.citations.contracts import SourceReference
    from dlightrag.engine.evidence.citations.projection import link_public_citations

    text = "> | A | B |\n> |---|---|\n>  "
    source = SourceReference(
        id="1", source_uri="https://example.com", workspace="test", download_locator="source"
    )
    assert finalize_answer(text, {}).answer == text
    assert parse_citations(text).rewrite(lambda citation: citation.marker) == text
    assert link_public_citations(text, [source]) == text
    rendered = render_answer_html(text, known_sources={})
    assert "<table>" in rendered
    assert rendered == render_answer_html(text + "\n", known_sources={})


@pytest.mark.parametrize(
    "text",
    [
        "```\nunterminated fence [1]",
        "> ```\n> nested unterminated fence [1]",
        "    indented code [1]",
        "Paragraph [1].  ",
        "| A | B |\n|---|---|\n| [1] | B |",
        "> - nested [1]\r\n>   continued",
        "## Heading [1]",
    ],
)
def test_parser_terminator_does_not_change_original_markdown_html(text: str) -> None:
    from markdown_it import MarkdownIt

    from dlightrag.engine.evidence.citations.syntax import citation_markdown

    assert citation_markdown().render(text) == MarkdownIt("gfm-like", {"html": False}).render(text)


def test_the_citation_syntax_is_a_plugin_the_grammar_is_given() -> None:
    from dlightrag.engine.evidence.citations.syntax import citation_markdown
    from dlightrag.engine.markdown.grammar import markdown_parser

    def citations(parser) -> list[str]:  # noqa: ANN001
        return [
            token.type
            for block in parser.parse("Revenue grew [1-2].")
            for token in block.children or ()
            if token.type == "citation"
        ]

    assert citations(markdown_parser()) == []
    assert citations(citation_markdown()) == ["citation"]


_TAGS = {"1": "5", "1-1": "5-2"}


@pytest.mark.parametrize(
    "text",
    [
        "```\ncode [9] [1]\n```\n",
        "`inline [9] and [1]`",
        "[9](https://example.com) and [link [1]](https://example.com)",
        "[官网][1]\n\n[1]: https://example.com",
        r"Escaped \[9] stays.",
    ],
)
def test_retag_leaves_code_inline_code_and_link_text_as_written(text: str) -> None:
    assert parse_citations(text).retag(_TAGS) == text


@pytest.mark.parametrize(
    ("text", "retagged"),
    [
        ("[1] says X", "[5] says X"),
        ("see ([1]) and [1-1].", "see ([5]) and [5-2]."),
        ("both [1][1-1] agree", "both [5][5-2] agree"),
    ],
)
def test_retag_reads_a_marker_under_the_new_numbering(text: str, retagged: str) -> None:
    assert parse_citations(text).retag(_TAGS) == retagged


@pytest.mark.parametrize(
    ("text", "retagged"),
    [
        # The space before a removed marker goes with it, and nothing else.
        ("fact [9] [8].", "fact."),
        ("line one [9]\nline two [9].", "line one\nline two."),
        ("x  [9]  y", "x   y"),
        # Nothing precedes a leading marker, and a bracket is no space.
        ("[9] says X", " says X"),
        ("see ([9])", "see ()"),
        ("- [9] item\n- [1] item", "- item\n- [5] item"),
        # A run of markers: each unknown one goes, each known one is read again.
        ("both [1][9][1-1] agree", "both [5][5-2] agree"),
        ("none [9][8]", "none"),
    ],
)
def test_retag_removes_an_unknown_marker_without_eating_what_stands_around_it(
    text: str, retagged: str
) -> None:
    assert parse_citations(text).retag(_TAGS) == retagged
