# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Runtime-gated LightRAG patches.

MinerU parser hygiene: LightRAG's MinerU IR builder indexes whatever the content
list holds, so two gaps are patched at the parser boundary: (1) a table, equation
or formula that carries an image but no payload is re-tagged ``image`` so the
pixels reach the drawing/VLM sidecar path instead of an empty chunk; (2) discarded
blocks, headers and footers are removed so they do not pollute chunks, KG
extraction, BM25, and citations. LightRAG itself maps ``chart`` blocks to
drawings and removes printed page-number items.

Docling request options: LightRAG's Docling client builds a fixed multipart
body, so the code/formula preset and PDF heading-level inference are unreachable
no matter how the parser service is configured. The patch forwards both and is
installed only when Docling is the active parser.

Parser outage reporting: LightRAG records whatever its MinerU or Docling client
raises as the document's failure, so a parser service outage looked like a
rejected document. Both clients name a transient transport failure
``ParserUnavailableError`` instead, since a per-file parser directive can route a
document to either engine.

Keep this module small and delete patches as upstream covers them.
"""

import logging

logger = logging.getLogger(__name__)


def apply(
    *,
    docling_active: bool = False,
    docling_code_formula_preset: str | None = None,
) -> None:
    """Apply all LightRAG patches. Idempotent."""
    from dlightrag.engine.rag.corpus.ingestion.parser_transport import (
        apply_parser_outage_reporting,
    )

    applied = []
    if docling_active:
        from dlightrag.engine.rag.corpus.ingestion.docling_options import (
            apply_docling_request_options,
        )

        if apply_docling_request_options(
            code_formula_preset=docling_code_formula_preset,
        ):
            applied.append("docling_request_options")
    else:
        from dlightrag.engine.rag.corpus.ingestion.parser_hygiene import (
            apply_mineru_content_list_hygiene,
        )

        if apply_mineru_content_list_hygiene():
            applied.append("mineru_content_list_hygiene")
    if apply_parser_outage_reporting():
        applied.append("parser_outage_reporting")
    if applied:
        logger.info("Applied LightRAG patches: %s", ", ".join(applied))
    else:
        logger.debug("LightRAG patches already installed or covered upstream")
