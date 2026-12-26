# Answer Resource Reading, Viewing, and Copying

This document owns how an Answer Run reads, views and copies its Resources: the `read_resource`,
`view` and `materialize` tools, extraction status and visual discovery, conversion routes and
snapshots, and adoption of an earlier Run's Resources. It also owns Resource Handles, acquisition
modes (direct fetch, rendered read, browser capture and download), held images, `source_access` and
Blob storage; [Domain Language](domain-language.md) defines **Resource** and **Evidence**.
Decisions: public URL admission, copying, the one stored-bytes read surface and adoption follow
[ADR 0016](adr/0016-one-run-resource-read-surface.md), browser reads
[ADR 0032](adr/0032-the-agent-browser.md).

## Scope

- A Resource belongs to one Answer Run: an accepted upload, an earlier upload re-registered for a
  follow-up or fork, a caller link, a search result link, a public URL the Agent chose, a page the
  Agent Browser captured or a file it downloaded
  ([Browser captures and downloads](#browser-captures-and-downloads)), or an earlier Run's Resource
  adopted by this Run.
- Answer Resources never invoke MinerU or Docling and never become corpus documents, chunks,
  vectors, BM25 rows or graph data. Agentspace files are not converted: `read(path)` decodes UTF-8
  or BOM-tagged UTF-16, and `view(path)` accepts standalone images only.
- `read_resource` and `view` are the Resources Module's tools; `materialize` is the Environment
  Module's, declared in a Run that holds Resources. An image attachment needs a vision-capable query
  model, else the request is refused at the door (`unsupported_resource_capability`) with no
  text-only fallback.

## Tools

### `read_resource`

- Takes a `resource_id` of this Run or an anonymous public `url`; given both, the `resource_id`
  names the Resource and the `url` is ignored. `offset` and `limit` say which lines are looked at,
  and `find` returns those of them that hold a text; `cursor` goes with none of the three. `read`
  takes an Agentspace path, with `offset` and `limit` of its own. A cursor continues a Resource; a
  URL read continues with the returned `resource_id`.
- `http.user_agent`, `http.accept` and `http.accept_language` apply only to the first direct
  acquisition of a URL and are refused after it was fetched or has a text view. Without
  `http.user_agent` the read names this product and version; a domain a Module registered a default
  for gets that User-Agent, only there.
- With an Agent Browser it also declares `rendered` ([Rendered reads](#rendered-reads)), refused with
  `http` options.
- Returns bounded text only. A page starts with
  `[resource: <id> | lines <a>-<b> | chars <a>-<b> of <n>]` (plus `extraction_status=<status>` when
  not `text`), holds one window sized to the observation capacity (the dynamic-context reserve,
  60,000 tokens or a third of the hard input limit), and ends with notes, visual handles and a
  `[more; cursor=…]` continuation, so a long Resource is read on by cursor, never cut. A Child on a
  smaller-window role has the page cut at its own capacity, with no cursor for the cut part.
- **Lines** are counted as ripgrep counts them: a line ends at a line feed only (not form feed or
  U+2028), and every carriage return (alone or before a line feed) is first made a line feed. Line N
  is line N of a `materialize` `markdown` copy, `read` and `grep`; an `original` copy's lines are its
  own bytes'.
- `offset` is the 1-based start line (at least 1) and `limit` the most lines (1–100,000); `limit`
  alone starts at line 1. Acquisition and conversion are those of a plain read. A read holds whole
  lines that fit the window; without `limit` it is a default page (at most 2,000 lines and 50 KiB),
  and an oversized line is cut by characters. Its cursor reads on. Visual handles are listed only on
  a page beginning at line 1. An `offset` past the last line is refused with the line count (and, for
  a failed fetch, its status and note) and admits no Evidence. The page is Evidence, exactly its text.
- **`find`** is a literal search of 1–256 characters within a line, any case, no regex and no line
  break. Both sides are compared after Unicode compatibility normalization and case folding
  (`２０２４` is `2024`, `（同比增长）` is `(同比增长)`), and any run of white space is one space. The
  answer is `[resource: <id> | find '<text>' | <n> matching lines of <total>]`, then `<line>:<text>`
  rows, one per matching line in order, and a line saying how to read around a row. A long line is
  cut to about 100 characters each side of its first match. At most 50 rows; when some are left out
  it says to narrow the text or `materialize` and `grep`. No match says `no matching lines`, with no
  fallback. With `offset` or `limit` only those lines are searched (to the last line without
  `limit`): the header reads `<n> matching lines | lines <a>-<b> of <total>`, and a range with no
  match says how many lines outside it hold the text. An `offset` past the last line is refused as
  for a read. It converts and acquires as a read does but only locates and admits no Evidence: cite by
  reading with `offset`.
- A regex, many lookups or a very large text are `grep`'s job on a `markdown` copy, read back with
  `offset` (the copy is not Evidence). A spilled output is read in order by cursor only; `offset`,
  `limit` and `find` are refused.
- Never attaches pixels, runs OCR, renders a document or calls a model. Reading an image returns its
  media type and size and points to `view`.

### `view`

- Takes exactly one of a `resource_id`, an admitted public `url` or an Agentspace `path`. `locator`
  and `cursor` are mutually exclusive, a path takes neither, and a URL view continues by its
  `resource_id`. `view(url)` shares acquisition with `read_resource(url)` and does not need text
  conversion to succeed.
- Attaches pixels as tool-result attachments for the vision-capable model of the calling Agent or
  Child (no separate VLM; a Child's result reaches its parent as text).

| Target | Result |
|---|---|
| Verified image | The source image; no locator or cursor |
| PDF with `locator=<n>` | Physical page `n`, rendered at 2× (144 dpi) |
| PDF without a locator | Thumbnails of up to 8 consecutive physical pages (longest side ≤ 900 px), labelled by page, stating the covered range (`covers physical pages a-b of N only`) and that thumbnails are not reliable small-text transcription, with a `cursor` for the next |
| Converted document with `locator=vis-…` | One embedded image from the adopted conversion |
| Anything else, hosted-extraction text included | An error naming what can be viewed |

- Each attachment's text carries `![label](evidence:<resource id>)`, the one way to put those pixels
  in front of the reader.
- PDFium renders one page at a time on demand under the process's lock on it
  (`engine/documents/pdf`, which every reader of a PDF goes through) and a 40-megapixel limit,
  independent of text extraction; only a `safety_refused` conversion refuses `view` for the rest of
  the Run. Office pages and slides are never rendered.
- Every image is charged to the answering model's image budget (count, bytes, pixels), shared by tool
  calls and replays, and prepared under its
  [image rules](retrieval-answer.md#evidence-and-images-in-context), so a page can arrive
  downscaled. An overview stops early when the budget runs out; a view that can attach nothing fails.
  A model without image support cannot view.

### `materialize`

- Takes a `resource_id` or public `url`, a `format` and an Agentspace `path`. It is declared only
  with execution `sandbox`, beside `write`; every Child holds it by default; nothing is copied unless
  the Agent asks.
- `original` (default) writes the admitted bytes byte for byte, so a process can open the file (a
  `read_resource` text view collapses line breaks inside CSV cells, and `bash` cannot reach a
  Resource). JSON or CSV to compute on is copied this way: what a sandbox command fetches itself is
  no evidence and carries none of the operator's per-domain headers. `markdown` writes the extracted
  text a read sees, with `read_resource`'s line numbers.
- It copies an upload (a lazy one loads as its first read would and spends that), a Web Resource's
  snapshot (hosted Extract text when the fetch failed and it became the snapshot), a browser download,
  a capture's HTML ([Browser captures and downloads](#browser-captures-and-downloads)) and an adopted
  Resource. An `original` copy works whatever the conversion state, failed and `safety_refused`
  included.
- It acquires on demand as `read_resource` does: a `url` registers under the same public-host policy, an
  unread search hit is fetched, and only a failed fetch is reported as its HTTP status without the
  URL. A Web Resource holding only a rendering copies its snapshot, fetched if absent; a rendering is
  not bytes the Resource admitted (a capture makes a rendered page one). Restoring a published
  product's bytes by bare handle never fetches or converts.
- Handles resolve as for `read_resource` and `view`, earlier ones adopted first
  ([Earlier Runs](#earlier-runs)): `original` needs only bytes, `markdown` needs the stored conversion
  view, and adoption spends this Run's attachment allowance.
- It is accounted as `write`: rooted in the Agentspace, never through a symlink, refused under
  `skills/`, by the integrity latch and by the quota, holding its path through the access scheduler,
  replacing an existing file. The settlement records the path's size, mode and SHA-256, and a copy under
  `notes/` is a Session Note within that budget. A refused path loads and adopts nothing.
- The copy is working data, not a source: bytes never enter model context, no Evidence or provenance
  is admitted, and a citation names the Resource and comes from a `read_resource` page. An attached
  file built from a copy is a new product with its own provenance.
- The result is `materialized <resource_id> to <path> (<media type>, <n> bytes)`. The tool is not
  read-only and its replay policy is `never` (a call pending at a crash settles unknown; copy again).

`source_access` records how far the Run went: a `read_resource` page with text and a `view` record
`read`, a `materialize` copy records `copied`; a `find`, a failure and a Resource with no public
address (upload, spilled output) record nothing; `excerpt` is a source seen only as a search result
([Citation And Presentation Finalization](retrieval-answer.md#citation-and-presentation-finalization)).

## Registration and acquisition

- Handles (`res-…`, `vis-…` for an embedded image) are opaque and minted from a random identity
  drawn at acceptance and stored with the prepared input, with no deployment secret, so a resume after
  credential rotation mints the same ones. Cursors carry text offsets, are HMAC-signed (not encrypted)
  with a key from that identity, bound to their Resource and representation, and never cross a Run.
- An upload is admitted only if a Run can read it (`application/answer/resources/admission.py`): an
  image, a convertible document, a listed text type, a `text/*` type, or bytes that verify as an image
  or decode as text. Every transport applies this at acceptance and refuses others as
  `unsupported_attachment_type`; the Web composer offers the listed types. A link is admitted whatever
  its address names, except one whose address or declared type names an image, which acceptance
  fetches, verifies within the image limits and pins, or fails.
- Current uploads, caller links, re-registered and adopted Resources share the
  `answer.generation.max_attachments` slots; search links and Agent-chosen URLs take none. An upload
  over `max_attachment_bytes` is refused, a larger fetched body fails the direct fetch, and uploads
  together stay within `max_total_attachment_bytes`
  ([defaults](configuration.md#answer-generation-and-attachments)).
- A public URL is checked for scheme and embedded credentials at registration, and for DNS and
  redirect policy at fetch ([egress boundary](security.md#answer-resources-and-execution)). Within a
  Run one normalized URL resolves to its first admitted snapshot. Fetched bytes are persisted before
  the result settles and never refetched in recovery.
- Direct anonymous HTTP runs first. If it fails or yields no text for a textual resource, the Extract
  chain of the Run's pinned Model Bindings supplies text once: its steps (Exa, Tavily, DeepSeek, Agent
  Browser) run in order where the chain places them and the first usable result wins
  ([Public Web Sources](configuration.md#public-web-sources)). The browser is a step only where named;
  a deployment without one passes it over and says so. A URL the local policy rejects never reaches a
  provider or the browser.
- Extract text becomes the snapshot only when the fetch failed. When the fetch succeeded but its bytes
  hold no text, the bytes stay the snapshot and the Extract text is their text view, so `view` and
  `read_resource` agree in any order. A browser rendering is a second representation, not Extract
  text ([Rendered reads](#rendered-reads)).
- The model sees an inventory of Resources with a kind: `image; view`,
  `PDF; read text or view physical pages`, `DOCX|PPTX|XLSX; read extracted text and embedded-image
  inventory`, the MIME type, or `resource; type verified on acquisition`.

## Browser captures and downloads

The `browser` tool ([Agent Browser](retrieval-answer.md#agent-browser)) turns the page as it stands, and
a file the page downloads, into Web Resources of origin `agent` with acquisition `browser_capture` or
`browser_download` ([ADR 0032](adr/0032-the-agent-browser.md)). Neither lands in the Agentspace by
itself.

- **Resources of their own.** Each is new and never enters the URL dedup map, so what a page showed
  after interaction cannot rebind the URL's snapshot. A capture takes no attachment slot or share of
  `max_total_attachment_bytes`, and `rendered=true` is refused on one.
- **Bytes, not a fetch.** A read converts the inline bytes and never fetches, extracts or renders. A
  capture is the serialized DOM in UTF-8 whatever its `<meta charset>` says, stored under its URL's last
  path segment with `.html` (`report.pdf` becomes `report.html`; `<host>.html` with no path segment,
  `capture.html` with no public URL), so it converts as direct HTML does. The call returns its handle
  and first window; a page with no text reads `no_extracted_text` and admits no Evidence but keeps its
  bytes.
- **Citation identity.** A capture is cited by the URL its page ended at, a download by its source URL,
  normalized as every Web identity. A URL with a credential or signature parameter, or not a public
  HTTP(S) URL (`blob:`, `data:`, `about:`), is never stored: the Resource is cited by its handle (source
  type `web_attachment` rather than `web_search`), as is a script-generated file.
- **Size.** `answer.generation.max_attachment_bytes` bounds both and stops a download's transfer. An
  oversized capture is refused (`the captured page exceeds <n> bytes`). A download refused for size, a
  transfer failing or unfinished within `navigation_timeout_seconds`, or being a fifth in one call is
  named in the result (at most twenty refusals, with a count of the rest), never fails the call and
  leaves no copy.
- **Downloads** are typed by filename, then PDF signature, else opaque. They become Evidence when read,
  not when admitted; with execution `sandbox` a process takes the file with
  [`materialize`](#materialize).
- **Settlement and recovery.** A handle is minted from the Agent Session, call and position, so a
  recovered Run mints the same. Bytes settle with the call, in its transaction (a `web` row with the
  citable URL or handle and the call's `intent_id`, plus a capture's conversion snapshot); a call
  pending at a crash settles unknown and buffered bytes die with the process. A resumed Run restores
  settled captures and downloads without a browser or reconversion, and refuses a row the Agent did not
  admit or that names a private locator. A later turn adopts one by handle
  ([Earlier Runs](#earlier-runs)).

## Rendered reads

A script-built page reaches `read_resource` as a shell: a loading or enable-JavaScript notice, or its
menu alone. A Run with an [Agent Browser](security.md#agent-browser-boundary) can read it as a browser
renders it, and a read of a page that carries scripts and gave under 500 characters of text says so.

- **Asking.** `read_resource(url=…, rendered=true)` or `(resource_id=…, rendered=true)` renders the page
  in the Run's browser, serializes the DOM after scripts ran and converts it as direct HTML. It applies
  only to a URL or Web Resource; a `path`, `http` options, a spill handle or a non-Web Resource is
  refused.
- **A second representation** appended to the same Web Resource with acquisition `browser_render`: it
  never replaces the admitted snapshot (`view` and earlier citations are unchanged), has no handle of its
  own, takes no attachment slot and is not in the manifest. The header reads
  `[resource: <id> | rendered | lines <a>-<b> | …]` and the note
  `Rendered view from the Agent Browser (browser_render)`, plus `; the page ended at <final URL>` when
  elsewhere. Its evidence cites the Resource's URL; it is the browser's assertion, not an attestation of
  what an anonymous GET serves.
- **Cursors** name their representation: a rendered continuation starts `r.`, a rendered visual
  inventory `rvisual.`; a cursor alone selects its representation. `rendered=true` with a direct-text
  cursor, or a rendered cursor on another Resource, is refused.
- **Images.** Only the rendering's embedded data-URI images are listed (`vis-…`); viewing one fetches
  and renders nothing.
- **A plain read** (no `rendered`, no cursor) of a Web Resource returns the first of: its own text view
  (fetch or hosted Extract); its rendering, when it has one and no bytes of its own or bytes without
  text; otherwise a fresh acquisition (direct fetch, then the Extract chain). These depend only on what
  the Run holds, so recovery gives the same.
- **The chain.** A chain that reaches the browser renders automatically. After a failed fetch the
  rendering is the only representation; after a textless fetch the bytes stay the snapshot and settle
  beside it. An automatic render never raises: its failure joins the `unavailable` note as
  `Agent Browser: <reason sentence>`.
- **Once per Run.** The first successful rendering serves every later read, Children included, and
  concurrent reads share one render; a failed or textless render pins nothing.
- **Bounds.** Each render uses a temporary context with no cookies, storage or service workers that
  accepts no downloads and closes when done (one not closed within ten seconds fails as `disconnected`
  and another browser is leased). At most four at once per browser. The page loads within
  `navigation_timeout_seconds`, settles for at most `settle_timeout_seconds`
  ([Agent Browser](configuration.md#agent-browser)), and the serialized page is within
  `answer.generation.max_attachment_bytes`.
- **Where the check ends.** DlightRAG checks the first URL as a direct read does and the form of the
  final URL; everything between (redirects and subresources) is confined by the deployment's network
  ([Agent Browser Boundary](security.md#agent-browser-boundary)).

An explicit rendered read that fails is a tool error with no effects and a fixed sentence per reason,
never page URLs or driver text. A page answering 403, 404, 429 or 503 is read with its body and a note
saying so, unless its markers name a bot filter.

| Reason | What the model reads |
|---|---|
| `not_configured` | The Agent Browser is not available in this Run. |
| `busy` | Every Agent Browser is in use by other Runs; try again later or work from the direct read |
| `unreachable` | The Agent Browser is unreachable, so this page was not rendered |
| `disconnected` | The browser disconnected while rendering; the next rendered read starts a fresh one |
| `timeout` | The page did not finish loading within the configured seconds |
| `navigation_failed` | The browser could not load the page, with its network error token when it has one |
| `egress_refused` | This deployment's egress proxy refused the connection: the site was never reached, and it admits ports 80 and 443 only |
| `download` | The URL starts a download, not a page |
| `too_large` | The rendered page exceeds the byte limit |
| `no_text` | The rendered page produced no text |
| `final_url_refused` | The page ended at a URL this deployment does not admit; nothing was admitted |
| `blocked` | A bot filter answered instead of the page, with its marker; nothing was read, and the model is told not to try to defeat the check |
| `verification_required` | The page shows a human-verification check, with its marker; nothing was read, and the model is told never to solve, bypass or outsource the check |

A rendering settles with its read (one `web_render` row: the HTML with its URL, final URL and admission
origin, plus the [conversion snapshot](#conversion-snapshots-and-recovery)). A resumed Run restores it
with zero renders, re-registering a Resource it knew only by its rendering. Lineage adoption does not
carry a rendering: it adopts the admitted bytes, if any, and renders again if needed.

## Extraction status and discovery

| `extraction_status` | Meaning |
|---|---|
| `text` | Decoded text of an unconverted resource, or Extract chain text |
| `usable_text_unverified_coverage` | The converter produced text; completeness unverified |
| `known_incomplete` | An omission is known: pages of a PDF that hold no words (named), an unrepresentable source, visuals the DOCX package audit found uncovered. The text there is stays; none is invented |
| `no_extracted_text` | No text, which does not prove the document is blank |
| `conversion_failed` | An ordinary conversion failure; no text evidence |
| `safety_refused` | An archive, resource-limit, deadline, admission or memory refusal |
| `image` | An image; use `view` |
| `unavailable` | A public URL yielded no citable text from direct HTTP or the Extract chain |

- A converted read says it is an extracted text view: a PDF adds its physical page count when PDFium
  can read it and, unless it was read page by page, that pages are not mapped to lines; other formats say
  coverage is unverified and a handle is an embedded image, not a page screenshot. The receipt of a
  `markdown` copy carries the conversion's own note.
- Visual handles: up to 8 per read, within a quarter of the text allowance (at least 32 tokens), with a
  `cursor` for a visual inventory that is not text evidence. A label shows only a supported location (an
  XLSX `Sheet!Cell` anchor, alt text, or for DOCX `package part <part>; location unknown`).
- A refused read returns `extraction_status=safety_refused; no evidence admitted` and tells the model
  not to try another parser or renderer.

## Conversion routes

Routing uses the filename suffix, then the declared MIME type. Converted formats are PDF, DOCX, XLSX,
PPTX, CSV and HTML (`.html`, `.htm`). Other non-images decode strictly (byte-order mark, declared
charset, then, for non-binary bytes, a detected encoding); undecodable bytes fail the read, and a
textual URL then falls back to the Extract chain.

| Format | Text | Images | Fallback |
|---|---|---|---|
| PDF | AnyDoc | PDFium page rendering, independent of text | Page by page with PDFium, once: see below |
| DOCX | AnyDoc | AnyDoc's typed image occurrences bound to verified package parts | MarkItDown once, each image bound to a referenced part by SHA-256 |
| XLSX | AnyDoc display values; cached formula results, no recalculation (an uncached formula cell is empty) | openpyxl images with `Sheet!Cell` anchors; external links not loaded | MarkItDown once |
| PPTX | MarkItDown | Embedded data-URI images | None |
| CSV | MarkItDown | None | None |
| HTML | MarkItDown, without the header of an inline XBRL report (contexts and facts for machines that no browser shows) | Embedded data-URI images | None |

- AnyDoc is exactly `firecrawl-anydoc` 0.2.5 (import `anydoc`); another installed version is a
  configuration error. It runs offline on admitted bytes with OCR rejected. MarkItDown runs with plugins
  disabled on admitted bytes with an explicit stream type, never fetches, fresh per call. A charset the
  declared media type names, if Python knows it, outranks `<meta charset>`; a rendered page is UTF-8.
- OOXML (DOCX, PPTX, XLSX) passes a central-directory preflight first: no duplicate or encrypted
  entries, at most 10,000 entries, 100 MiB per entry, 512 MiB uncompressed in total, 100× expansion.
- One 120-second deadline covers preflight, AnyDoc and fallback. It stops new work from starting or
  being adopted but cannot bound memory or interrupt native code already running.
- AnyDoc refuses a whole PDF for one page it would rather recognise: a scanned signature page, or a font
  whose characters it does not trust (every page of a bank's annual report can have one). Such a PDF, and
  one it finds unsupported or malformed, is read in parts. The pages it named, or all of them where it named
  none, give the words they hold, each after a line `<!-- page N -->`; each run of the others goes back to
  AnyDoc as a PDF of its own and keeps its tables, after `<!-- pages N-M -->`. Pages without words are named.
- An Office file falls back only on an AnyDoc initialization, malformed-input or missing-part failure. Every
  fallback happens once, after AnyDoc ends, within the deadline, with the reason recorded; an empty result is
  `no_extracted_text`. Resource limits, unsafe archives (encrypted entries included), failed image binding,
  deadline, cancellation and memory exhaustion are `safety_refused` and never fall back. An encrypted PDF, a
  password-protected Office file and an XLSX whose image extraction fails are `conversion_failed` (text is
  never adopted without its images).
- Why not AnyDoc for HTML (unsupported), PPTX (it drops a missing slide silently) or CSV (it mis-decodes
  Shift-JIS silently); CSV line breaks inside a cell become spaces and short rows are padded.
- DOCX images come from typed assets: the package audit marks the read `known_incomplete` when the source
  references visuals they do not cover (header, VML, external, chart, embedded object), never fetching
  them. An asset that is not a supported image or differs from its part, or a fallback image matching no
  referenced part, is `safety_refused`; one matching several parts stays unmapped and is
  `known_incomplete`. In XLSX, number formats other than percent, date, currency and custom, and drawing
  types other than images, are unverified.

## Conversion snapshots and recovery

- A Resource's first conversion in a Run is its snapshot: text, images with locators, status, converter
  and version, fallback reason, pages without words and page count, note, input digest (SHA-256 of source)
  and output digest (SHA-256 of text). A failure records status and converter with empty text.
- It settles with the tool result as `conversion.json` plus one `conversion_asset` per image, through the
  owner-scoped resource and Blob settlement, with no cross-owner cache.
- Later reads, cursors and recovery reuse it and never rerun parser selection after a dependency change;
  recovery checks output, asset and input digests first.
- Concurrent reads share one conversion, and cancelling one cancels it for all: no fallback starts and an
  unfinished one settles `safety_refused` for the rest of the Run. Closing the registry joins running
  native conversions (publication views too) before dropping views.
- A rendered page or viewed image settles as a derivative attachment with its source Resource, exact
  provenance (page and overview flag, or embedded handle, anchor and part) and digest; identity hashes
  provenance and bytes. Replay restores the bytes; nothing is pre-rendered.

## Earlier Runs

- A follow-up or fork hydrates earlier image attachments only from its selected Session lineage,
  retaining the occurrences under its own lease and checking each Blob digest (missing, mismatched or
  unauthorized bytes fail), charged to the consuming model's image budget. Hydration registers no handle.
- A Child with its parent's context gets only the images pinned in that context, from bytes the Run
  holds; it adopts nothing, needs image support and is charged once per image.
- Earlier uploads re-registered for a follow-up or fork load only when read, viewed or copied. A Run-API
  follow-up or fork re-registers the parent's uploads and links; a Web follow-up re-registers the uploads
  of succeeded turns, newest first, up to the attachment allowance left.

**Lineage adoption** is on by default (`answer.generation.lineage_adoption`). When `read_resource`, `view`
or `materialize` names an unknown handle, or the finished Answer places an image this Run does not hold, the
loader looks in the same owner and Agent Session for a retained row of an adoptable kind (fetched Web body,
tool attachment, Published Artifact, or a Resource an earlier turn adopted; not a rendering) with a matching
Blob digest.

- An image the Answer places is adopted under the id the Answer names it by, if it could be placed in its own
  turn: a tool attached it, or that turn adopted it.
- A stored conversion view is checked before registration (decodes, same handle, matching input digest);
  one that fails refuses adoption ("the document was not converted again"), every time.
- What a tool names becomes a Resource of this Run under a new canonical handle with the earlier one as
  alias; the stored view, images and conversion facts carry over unchanged. A later turn adopts it again by
  the new handle.
- The adoption is written as this Run's own rows (adoption with handle, bytes, alias and declared sources
  of a product, [ADR 0038](adr/0038-an-interactive-report-is-built-by-a-toolkit.md); view; images) in one
  transaction under the Run's lease, on the conversation's Agent Session even when a Child adopted, so
  origin cleanup cannot invalidate it. It holds even if the call then fails (cancel, stale cursor, no
  viewable target). If the write fails nothing is kept and asking again retries; an unknown outcome may
  have landed and is restored at the next resume; a lost lease writes nothing.
- One earlier Resource at a time. Two handles for the same file (name, declared MIME type, SHA-256) are one
  adoption with merged aliases and the first view adopted is its only view.
- A resume restores adopted Resources under their recorded handles without reading the lineage; a restored
  one takes slot and bytes and is never refused, and a stored view with no matching row fails the resume.
- Newly adopted bytes are stored-view-only and never converted by this Run. A convertible document reads
  text only through a stored view (adopted, restored, or one the Run holds for the same bytes); other
  formats are decoded from the bytes. Without a view, `read_resource` refuses without adopting and names
  the remedy (re-read from URL or attach again, or for a PDF view pages); `view` can still adopt for
  pixels and `materialize` for bytes, but later text reads refuse, also after recovery.
- Publication stores that view for a convertible Published Artifact: the publishing Run converts it under
  read limits and records snapshot and images under the product's handle and the Session, in the publish
  transaction. With adoption off none is built. One publication shares one 120-second budget; a product
  that fails or misses it publishes without a view. Every product is reached by
  `read_resource(resource_id='artifact-…')`; versions of a path share the handle and a later turn adopts
  the newest with its own view only.
- Adopted bytes matching a Resource the Run already holds (name, MIME type, SHA-256) keep that Resource's
  first-admission state: a convertible one keeps its own conversion, and one adopted without a view takes
  the first stored view for those bytes. Uploads load lazily and never match.
- Newly adopted bytes take an attachment slot and count toward upload limits; past the allowance the call
  refuses with "too many attachments; the earlier document was not adopted into this run".
- A Run with Resources tells the model an earlier turn's id may still resolve and that only a refusal
  means attaching again. Cursors are per Run: an earlier turn's is refused.

## Resource terms and acquisition modes

[Domain Language](domain-language.md) keeps **Resource** as one concept; this contract's terms are:

- **Resource Handle**: owner/run-scoped address through which prepared, fetched, evidence-backed, spilled
  or published content survives recovery (opaque except a Published Artifact's deterministic
  `artifact-<hash>`); later Runs of the Session may adopt it.
- **Web Resource**: a run-scoped public HTTP(S) Resource from a caller, Web Search, an Agent-chosen URL or
  the Agent Browser; admission origin and acquisition mode are distinct facts: direct fetch or Extract
  chain (first durable snapshot per URL per Run), **Rendered Read** (`browser_render`, a second
  representation), **Browser Capture** and **browser download** (distinct Resources).
- **Resource Materialization**: an explicit copy into the Agentspace (`original` or `markdown`), mutable
  working data and not Evidence.
- **Held Image**: pixels a Run holds as a Resource, placed with `![label](evidence:<resource id>)`; not a
  citable source.
- **Source Access**: how far a Session reached each public source (`read`, `copied`, `excerpt`), projected
  on sources and optionally written for a Skill declaring `source_access`; a record, never a gate.
- **Blob / Orphan Blob**: owner-scoped immutable bytes addressed by digest; an unreferenced complete Blob
  is eligible for grace-delayed cleanup.
