# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What Answer reads out of a model-written answer's Markdown: link targets and rendered text.

The grammar is ``engine.markdown``'s; an answer's grammar adds the citation syntax, so these
read it through ``citation_markdown``.
"""

import re
from collections.abc import Callable
from html import unescape

from dlightrag.engine.evidence.citations.syntax import citation_markdown

_LINK_PARSER = citation_markdown()


def link_targets(answer: str) -> list[str]:
    """Distinct HTTP(S) link destinations in reading order, excluding image alt text.

    Code, math, titles and unused reference definitions do not emit link_open
    tokens. Repeated destinations are read once, even though every actual link
    occurrence can be presented as a card.
    """
    targets: dict[str, None] = {}
    for block in _LINK_PARSER.parse(answer):
        if block.type != "inline":
            continue
        for token in block.children or ():
            if token.type == "link_open":
                href = str(token.attrGet("href") or "")
                if href.startswith(("http://", "https://")):
                    targets.setdefault(href, None)
    return list(targets)


_MARKUP_TAG = re.compile(r"<[^>]{0,4096}>")


def rendered_text(answer: str) -> str:
    """The words a reader of the rendered answer sees, with its markup removed.

    A content gate has to read what the reader reads. A reproduction can be split into
    Markdown links or emphasis so that the source text holds no long run while the rendered
    paragraph is the document word for word, so the answer is rendered and its tags are
    dropped before the gate decides.
    """
    return unescape(_MARKUP_TAG.sub("", citation_markdown().render(answer))).strip()


def mask_markdown(answer: str, mask: Callable[[str], str], placeholder: str) -> str:
    """Mask one Markdown answer, falling back to the placeholder when its rendering leaks.

    The mask works on the source text and the reader sees the rendered text; where the two
    disagree — a run broken by link syntax in the source and whole on the page — there is no
    span to replace in the source, so the answer is withheld rather than shipped.
    """
    masked = mask(answer)
    rendered = rendered_text(masked)
    if mask(rendered) != rendered:
        return placeholder
    return masked
