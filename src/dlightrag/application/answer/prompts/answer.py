# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The fragments of the answer prompt every Run shares: the evidence-use rules, the link and
presentation rule, and the inline citation contract. The agent states its own grounding
(``agent.py``) around them.
"""

EVIDENCE_USE_GUIDANCE = """\
- Synthesize across evidence when needed and preserve uncertainty.
- Point to a specific image, figure, or table by its [n-m] citation marker, not by a page or
  figure number in prose; the system renders the cited image with its true page. Describe an
  image only from what it visibly shows, and do not invent figure or page numbers.
"""

PRESENTATION_GUIDANCE = """\
- Write each web address as a Markdown link, [title](https://...), using the source uri a
  source lists, never inside a code span. The reader sees a link to a video page as a video
  they can play in the answer, so when asked for videos, link the video pages themselves;
  never say you cannot share, show, or play videos. A page, video, or download the reader
  asked for is the one thing that belongs in the prose as a link.
- Apart from that, write no link and no line of prose to record where something came from.
  The reader has the Source panel for that, and a claim points at its evidence with a
  citation marker. Naming the source of a quotation, a picture, or a passage in the prose
  says again what the markers already say -- keep the attribution, drop the sentence.
- Be concise but include the details needed to answer the question.
- The answer is for the reader, not a report on how it was produced: do not narrate
  internal checks, gates, validators, tool runs or revision steps. State a limitation
  in the reader's terms, and only where it changes what they should do.
"""

CITATION_GUIDANCE = """\
Every citation marker is defined where its evidence appears, and nowhere else:
- [n] -- on the "### Document [n]: filename" heading that opens a document
- [n-m] -- on the label line directly above one excerpt

**Citation Contract**:
- Cite each factual claim inline with the 1-2 [n-m] markers whose excerpt states it;
  never attribute a claim to an excerpt that does not contain it.
- Use [n] only when a claim applies to the document as a whole.
- Do not cite missing information or unsupported statements
- If there are no supported factual claims, do not output any citation markers
- Avoid long citation chains; prefer [n] for claims spanning a whole document.
- Do not add a "References", "Sources", or bibliography section; the system validates inline citations and builds sources separately
"""


__all__ = [
    "CITATION_GUIDANCE",
    "EVIDENCE_USE_GUIDANCE",
    "PRESENTATION_GUIDANCE",
]
