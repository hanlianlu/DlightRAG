# ADR 0051 — a report carries the fragment it was built from

`html-report` writes the fragment it read into the report's head, deflated and base64-encoded with
its own digest, and `html-report source report.html src.html` writes it back byte for byte. A
conversation that must change a report it published reopens that report and gets its source, rather
than relying on a working copy that may no longer hold it.

## Status

Accepted and implemented in `html-report` (`chart-render/html_report.py`).

## Context

The HTML report is a build output: the Skill's own command line builds it from a fragment, usually
`report/src.html`, and the built file is never patched by hand (`html-report check` refuses a
document edited after it was built, [ADR 0038](0038-an-interactive-report-is-built-by-a-toolkit.md)).
Changing a published report therefore means rebuilding it from its fragment.

The fragment sits in the Agentspace, which is the conversation's mutable working copy and not a
guarantee ([ADR 0052](0052-a-deliverable-carries-what-it-was-built-from.md) says what that means for
a deliverable; [ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md) says what is carried
from one Run to the next). A published report is a Resource: digest-addressed, immutable and
reachable by handle from any later Run of the Session
([ADR 0013](0013-lineage-adoption-of-earlier-run-resources.md),
[ADR 0023](0023-a-published-product-is-a-resource.md)). A follow-up that holds only the published
report holds a document it must not hand-patch and, once the working copy is gone, no source to
rebuild from. The one deliverable the toolkit produces by compilation would be the one that could
not be iterated on.

The source is small next to what it builds: ECharts is inlined once and dominates the document, and
the fragment is the compressible half, HTML with the data rows in JSON blocks.

## Decision

**The document carries its source.** `build` writes the fragment it read into the document's head as
`<script type="application/json" id="report-source">`, holding the format version, the codec
(`zlib+base64`), the byte count, the SHA-256 of the fragment, the `--title` the report was built
with when one was given, and the deflated fragment. Deflated because the report has a size limit and
the fragment holds the rows; base64 because the fragment holds the end tag of a script and every
other encoding has to be escaped. The block sits in the head, so the body stays exactly the author's
fragment in one wrapper, and it is inert: the runtime reads `data-*` and `chart-*` blocks only.

**`source` writes it back, and refuses what it cannot trust.** `html-report source report.html
src.html` — `-` for standard output — verifies the block's format and codec, decodes it, checks the
digest, and refuses a document with no block (built by an older toolkit, or with the block removed),
a block this build cannot read, or bytes that do not match the digest the block carries, naming
which. A round trip is exact: rebuilding the extracted fragment reproduces the document byte for
byte. Two build flags shape the document beyond the fragment. `--title` is in the block, and
`source` says on stderr which title the report was built with, so it is not silently lost.
`--lang` is the document's own `<html lang>`, which `check` reads back.

**`check` reads the same block.** `html-report check report.html` decodes the carried fragment,
rebuilds it, and refuses a document whose bytes differ from the rebuild or that holds no paired chart
([ADR 0038](0038-an-interactive-report-is-built-by-a-toolkit.md)); the attach-time delivery note
reports whether a page carries the block ([ADR 0058](0058-a-skill-declares-the-verifier-of-its-delivery.md)).

**The loop is stated where the author is.** The `interactive-html` Skill's Build section says the
follow-up reopens the published report by the `resource_id` in its `artifact:` link, materializes it,
and runs `source`; `html-report source --help` states the same.

## Consequences

- A report is a self-describing artifact: any later Run, any lane, any machine that holds the report
  can rebuild it. Iteration depends neither on the Agentspace still holding `report/src.html`
  ([ADR 0052](0052-a-deliverable-carries-what-it-was-built-from.md) says when it does not) nor on the
  Run that wrote it.
- The document grows by the block, which is the fragment deflated and then base64-encoded: a small
  share of a document that already inlines ECharts, and well inside the 20 MiB artifact limit
  that bounds what a report may hold.
- The embedded block is not evidence and not a second statement of the report: it is the input. It is
  invisible to the reader, and the body-composition test
  (`test_the_toolkit_adds_no_footer_credit_watermark_or_timestamp`) keeps it that way.
- A block edited after the build is refused by `source`, and a document edited after the build is
  refused by `check`, rather than either being silently rebuilt from stale input. That is the digest
  and the byte comparison doing their jobs, and the remedy in both cases is to take the fragment
  from the report as it was published.
