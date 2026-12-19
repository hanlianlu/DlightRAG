# A video Artifact plays, and a video link becomes a card

An Agent that produces or receives a video has to be able to show it. This
decision states what "show" means on the Answer surface — the file plays in a
native player, a link to someone else's video becomes a card, and a link the
platform recognizes can play in place when the reader asks — and what it
deliberately does not mean: no ingestion, no loosened sanitizer, no embed that
loads before the reader acts.

## Status

Accepted and implemented. Publication, delivery, both Answer surfaces, address
autolinking, video link cards and the reader-activated player are in place; see
[Consequences](#consequences) for the bounds and the accepted residuals.

## Context

A video is the first Artifact class the product cannot read. The binary
converters admit HTML, CSV, PDF, DOCX, PPTX, and XLSX for text; images are
checked against a model's image budget; every other media type is published
with the `download` presentation. Three facts decided the shape of this
decision:

1. **The browser is the only decoder we have.** No ffmpeg, no container parser,
   and no plan to add either to the service image. Whatever a `<video>`
   element cannot play is not playable here, and that is a fact to present, not
   a gap to close.
2. **The player must not live inside the sandboxed HTML frame.** The Active HTML
   Artifact boundary declares `media-src data: blob:` yet forces `fullscreen`,
   `autoplay`, and `picture-in-picture` to `'none'`, and closes `frame-src` and
   `object-src` (`frontend/ui/active-artifact-frame.ts`). The Answer surfaces
   render a player in the main document instead, where the native controls keep
   fullscreen.
3. **A remote image already loads in the Answer.** `![x](https://example.com/a.png)`
   reaches the browser as an `<img>` fetched from that origin whenever the Run
   stored no bytes for it (`rewrite_image_sources` leaves such a source alone),
   so "the surface never makes a third-party request" is not an invariant this
   product has. Any decision about link cards starts from that fact.

The alternative to this decision is teaching the Agent to understand video
(frame extraction, transcripts, model analysis). That is out of scope: it
depends on an ingestion path this product does not have and on a scope (screen
capture, recorder consent, per-user recording) that is not defined.

## Decision

### A published video is a `video` presentation

Publication admits `.mp4`, `.m4v`, `.mov`, and `.webm`, mapping each to the
container the extension names: `video/mp4`, `video/quicktime`, or `video/webm`
(`_MEDIA_BY_EXTENSION` in `agent_modules/artifacts/publication.py`). All four
publish as `presentation: "video"`. Placement stays the Answer's own statement,
exactly as it is for images: the Model writes the reference, and a captionless
`![…](artifact:clip.mp4)` is what makes it play in place. A video the Answer
attaches without placing keeps the Artifact card, because the framework's
trailing affordance (`artifact_link`) is a plain reference, not a request to
spend the reading column on a player.

### Identification is content-based and intentionally weaker than parsing

The bytes must identify as the declared media type. Identification is
`magika` (`_identify_media_type`), a declared dependency that the binary
converters also use. This is a weaker bar than published images (Pillow
`verify()`), Office documents (OPC entry preflight), and PDFs (page count): a
container whose header survives truncation is admitted. What a viewer then sees
is the element's own error path, and the caption keeps an escape hatch. A
structural container parser is deliberately not introduced.

### Delivery serves video inline, and the player streams

Video joins images and PDFs as a `safe_inline` media type, so the Artifact
endpoint answers with its own media type, `Content-Disposition: inline`, and
`Accept-Ranges: bytes` (`artifact_response` in
`adapters/http/artifact_delivery.py`; the browser and the REST routes both use
it). The player points at that authenticated same-origin URL; bytes are never
inlined into the Answer document, and seeking costs one range request.
`?download=1` forces `application/octet-stream` with
`Content-Disposition: attachment`.

### The Answer renders two different things, chosen by the Model

An inline placement (`![](artifact:clip.mp4)`) renders a native
`<video controls preload="metadata" playsinline>` inside a figure, sized by the
answer column with the same 70vh ceiling images use; fullscreen belongs to the
browser. The figure's caption always carries "open in a new tab" and
"download", so a container this browser cannot decode still has a path. A video
the Answer never places renders the Artifact card, and the framework's trailing
affordance for it is a plain reference rather than an inline one — deliberately
unlike images, whose affordance is inline. The Canvas plays the same URL in its
own player.

### Bare addresses become links, narrowly

Autolinking applies to what the Model writes — answers and Markdown Artifacts —
and is deliberately narrower than GFM. It admits an address that names its own
scheme and refuses to guess one from a top-level domain, because this product's
own vocabulary is full of words that end in a real one — `report.md`,
`build.sh`, `clip.mov`, `archive.zip` — and each would otherwise become a link
to `http://report.md`. Email autolinking is off as well: the fragment sanitiser
admits only `http`, `https`, `data`, and `blob`, so a `mailto:` href would be
dropped and leave an inert link behind.

The renderer also bounds an address at CJK text, which is what a linkify rule
reads straight through: CJK punctuation always ends the address, a CJK run that
opens a path or query component belongs to it, and a CJK run that merely
continues a segment leaves the address ambiguous — an ambiguous address stays
text, because a wrong link is worse than a plain one. The rule is one boundary
(`_AddressBoundary` in `engine/markdown/grammar.py`) applied through linkify's
own schema-validation seam, so markdown-it's inline pass and its core pass bound
an address identically. A source chunk quotes a document, so a bare address
inside a quotation stays as the parser produced it (`_md_chunk` disables
linkify). One edge is accepted rather than solved: an address that continues a
preceding token (`blob:https://…`, `see:https://…`) leaves the outer token as
text and links the address it contains, because refusing it needs the pass that
reads that context, and a Chinese sentence whose address touches the prose needs
the pass that does not.

### A linked video becomes a card

A link whose page declares itself a video — Open Graph `og:type` of `video.*`,
or the presence of `og:video` — becomes a card built from the page's own
`og:title`, `og:image`, and `og:description` (`application/answer/links/cards.py`).
This is a scope, not a site allowlist: YouTube (`og:video:url` to
`youtube.com/embed/…`) and Bilibili (`og:video` to `player.bilibili.com/player.html`)
declare it identically, while an ordinary page (`og:type: website`) stays a plain
link, and a page that declares a video but no `og:title` yields no card. A bare
address the Model writes becomes an ordinary hyperlink whether or not the card
rule matches it, so the two features compose rather than compete: every address
is readable and clickable, and only a verified video link is additionally
presented as a card. Citation controls and links inside source excerpts never
become cards. A prose recommendation may become a card even when the same URL
also appears in References: being evidence does not stop a video from also being
the answer's deliverable.

A card is a link out. It carries the page's own cover image, title, description,
and site name; the browser reads that image from the platform's CDN, exactly as
it already reads a remote image an answer writes. The answer-sanitizing
allowlists are unchanged and admit no `<iframe>` or `<video>` from answer HTML.

Reading the pages happens during the Answer's own settlement
(`collect_link_cards`, called from `application/answer/execution/finish.py`),
under bounds: the first six distinct addresses an answer writes are read for at
most three cards, each with a four-second deadline that includes waiting for the
shared network admission and a 2 MiB ceiling on the decoded prefix. They are read
together, so an answer with six links costs about one deadline rather than six.
Reaching the byte ceiling closes the response stream and keeps the prefix; an
irrelevant large body cannot invalidate metadata already read, and real video
pages put their metadata late (a YouTube watch page carries it near 700 KiB).
Complete-document fetch and download keep their separate oversize-rejection
contracts. The read is the same anonymous, SSRF-guarded public fetch an Agent URL
read uses (`fetch_public_http_prefix(..., agent_url=True)`): an address carrying
a signed query is not read at all, and every redirect is revalidated. An address
that is unreachable, too slow, declares nothing within the prefix, or answers
with anything but HTML stays the plain link the Model wrote — a card is never a
reason to fail an answer. This does not bypass a platform's refusal: an HTTP 412
remains an ordinary link.

### A recognized link offers a player the reader activates

A video link may play where the reader meets it without becoming a Published
Artifact and without granting answer HTML any execution permission. The product
uses free, self-hosted embed resolution and official provider players, not a paid
aggregator or a second frontend framework.

**Recognition is local and independent of card metadata.** An actual sanitized
prose anchor whose URL matches the bundled provider registry is a playback
*candidate*: the projection that builds an Answer's presentation
(`build_answer_presentation`) attaches a `video_links` descriptor for it, whether
or not its page declared anything, and a Markdown Artifact's presentation goes
through the same projection. Code, image alt text, citation controls and source
excerpts do not authorize a player. A numeric citation link keeps its citation
role when its source id and destination match an admitted Source, so it offers no
player, while a recommendation to the same URL remains eligible. Recognition makes
no outbound request and is derived when the Answer is read: history neither
refetches metadata nor rewrites a stored Answer.

**The reader's Play action resolves it.** The candidate renders `dl-video-playback`
(`frontend/ui/video-playback.ts`) with the card's cover and text when a card
exists, and with the plain link when none does. No resolver request is made and
no player exists before the click. Play posts the URL to `POST /web/api/video-playback`,
an authenticated, CSRF-protected resolver that neither mutates a Run nor reads
history; the browser then replaces the media area in place with a separate
`<iframe>` carrying only the playback permissions it needs
(`sandbox="allow-scripts allow-same-origin allow-presentation"`,
`allow="autoplay; encrypted-media; fullscreen; picture-in-picture"`,
`referrerpolicy="strict-origin-when-cross-origin"`). A small control that opens
the original link stays available in the preview, loading, player and error
states, and a Stop control restores the preview while a player loads or plays.
Resolver failure returns to the preview with an accessible error and the link
out. Provider refusal inside a cross-origin frame is not observable without the
provider's SDK, so the platform shows its own error, and an iframe `load` event
is not taken as evidence that video plays. A response that offers an SDK-only
player or several frames resolves to no player (the resolver answers 422), and the
reader keeps the link out; a page that declares a video but matches no registry
scheme stays a card that links out.

**One external playback owns the browser document at a time**, pending resolution
included: selecting B aborts A's pending read and removes A's iframe, and A
returns to its preview. Closing or removing a player tears it down. There is no
background playback and no saved position. Native video Artifacts keep their own
independent controls.

**The registry is bundled data.** A pinned MIT-licensed oembed.com registry
(`adapters/http/browser/oembed-providers.json`, revision
`f87a746d7701396b86a7b5f4182ea412c870cb58`, 383 provider records, its license
beside it) supplies generic URL matching and fixed publisher endpoints
(`oembed_catalogue.py`), with no hosted aggregator and no live registry fetch.
YouTube, Vimeo and Bilibili are the three publishers with explicit mappings
(`video_playback.py`), which keep their own identifiers, offsets (`start`/`t`,
Bilibili's `p`) and player addresses (YouTube's is its no-cookie host), and which
still resolve when metadata is unavailable; they are examples, **not the support
boundary**. Every other registered publisher uses the same parser and transport and
needs a valid oEmbed response. Only fixed anonymous HTTPS endpoints that offer JSON are used;
XML-only, discovery-only and templated endpoints are not guessed, a scheme's
authority is matched apart from its path so a hostile path cannot pose as a
publisher, and an unregistered host cannot make the resolver call an arbitrary
endpoint. Acquisition is the bounded, anonymous public HTTP path (a four-second
deadline that includes admission, a 64 KiB response cap, DNS pinned, redirects
revalidated).

**A registry match is a candidate, not proof of video.** The remote type is
unknown until activation; the card does not advertise technical resolution.

**Player destinations are bounded by data.** The registry's publisher and
endpoint domain families — the recorded host without a leading `www.`, and its
subdomains — bound the frames a player may use. Small official mappings and a
reviewed `additional_player_domains` list add explicit player hosts; the one
entry is Wistia's `fast.wistia.net`. Provider HTML cannot grant an unrelated
domain. The permissions travel with the selected link and the browser checks
them again (`officialPlayer` in `frontend/api/video-playback.ts`: HTTPS, no
credentials or port, not this application's own host), so a resolver response
cannot widen them. A legitimate player on a separate unrecorded CDN stays
unsupported until its permission is reviewed as data; updating the snapshot or
the list is a reviewed code and data change, never a runtime permission
expansion.

**Embed HTML is data to parse, never markup to insert.** A standard
`type: video` response with exactly one permitted HTTPS iframe yields a typed
player descriptor (`embed_url`, `aspect_ratio`); its attributes and scripts are
never copied. Where an official mapping applies, oEmbed never overrides the
identity the link chose.

**Playback is a browser presentation capability**, not a Run, Resource,
Evidence, Artifact publication or video ingestion. It uses no model or tool
authority and sends no conversation content to a provider. No provider SDK or
player loads before activation; the card's cover image and any other external
cover remain ordinary external requests, so this is not a zero-third-party-network
claim. Official playback exposes the reader's IP address, browser information
and platform cookies to the platform, subject to browser rules, and the platform's
ads, region and login restrictions and denied embedding remain the platform's
behavior; that is the cost of playing at the source, and the player's part of it
begins only when the reader presses Play. The reader's request carries no
conversation path, question, answer or DlightRAG credential to the platform.

## Considered options

- **Loosen the sanitizer to allow `<video>`/`<iframe>` in answer HTML.** Rejected:
  the typed-part renderer already exists for exactly this (a non-markdown part
  is rendered by Lit from validated data), so loosening the HTML allowlist buys
  nothing and costs the invariant that sanitized HTML is the only same-DOM sink.
- **Reuse the Active HTML Artifact frame for playback.** Rejected: it is a
  deliberate consent boundary with `frame-src`, `object-src`, and `fullscreen`
  closed; a self-contained `data:video/mp4` document does pass publication, and
  that remains a demo path rather than the product surface.
- **Generate frames, transcripts, or model descriptions of the video.** Out of
  scope here; recorded above as the deliberately deferred alternative.
- **A site allowlist for video links.** Rejected in favour of the declaration
  the page itself publishes; a provider that declares nothing visible (Bilibili
  served to a plain HTTP client one moment and OG the next) degrades to a link.
- **A fixed height for the inline player.** Rejected: the ceiling that images
  already use (70vh) expresses "fits the reading column", and fullscreen is the
  user's control, not ours.
- **A hosted embed aggregator, or a provider SDK in the main application, so
  that any watch-page URL plays.** Rejected: the free route does not promise
  arbitrary website compatibility, and a SaaS fallback, a generic plugin
  architecture, transcription or stream extraction is not introduced to make one
  more URL play.
- **Autoplay on the card, or playback as soon as a recognized link renders.**
  Rejected: nothing is requested from a platform before the reader acts.

## Consequences

- **One grammar, not reconstructed source positions.** Settlement takes distinct
  HTTP(S) destinations directly from the shared answer parser's `link_open`
  tokens (`link_targets`), and the browser attaches its rendering rules to that
  same grammar, including autolinking and math. Code, link titles, image alt
  text and unused reference definitions produce no link occurrences, so they
  trigger no page reads. A locator that searches normalized source text is not
  used: a blockquoted code span followed by a link whose title repeats the same
  backticks and URL would make it take the title for the code span. The shared
  occurrence fixtures (`frontend/ui/fixtures/link-card-occurrences.json`) are run
  by the settlement read and by the real DOM alike, including that case with a
  genuine occurrence of the same URL added.
- **Cards upgrade actual links.** The wire keeps canonical Markdown intact and
  carries card metadata separately. After both existing sanitizers, the browser
  upgrades each matching anchor with a Lit-rendered card, or with the player when
  the anchor is also a playback candidate. A URL elsewhere cannot authorize
  rewriting code or title text: only that DOM anchor is replaced. Repeated links
  share one page read but can each display a card. Citation controls retain their
  source-opening action; source chunks never run this upgrade. Parts are derived
  when an answer is read and never stored, so there is no `link_card` part type;
  stored card metadata renders through this upgrade, and an answer settled with no
  metadata keeps plain links. Cards are collected at settlement only, so an
  existing answer is not rewritten or re-fetched when history is viewed.
- **Typed resources do not split the grammar.** The browser parses the complete
  answer once, placing Artifact and Evidence Image tokens through server-created
  span placeholders. Typed parts carry a nonnegative `slot` identity; Lit mounts
  them at those placeholders, leaving surrounding lists, tables and paragraphs
  intact. This also prevents a resource-looking string inside code from splitting
  the source into fragments that would create false links when reparsed. No new
  sanitizer permissions are needed: span and class are already admitted.
- **Weaker video validation is a recorded residual,** not an oversight; the
  escape hatch in the caption is what a truncated or undecodable file gets.
- **A browser that cannot decode the codec** (for example HEVC where the user's
  platform lacks it) shows an empty player with the caption's open/download
  links. That is accepted: choosing a codec is the producer's decision.
- **Only the browser and the REST routes stream.** The REST Artifact endpoint
  answers with the same inline, ranged response; an MCP result carries no
  Artifact URLs.
- **The three surfaces change together.** Publication, delivery, wire validation
  (REST and browser), the frontend Artifact union, both Answer surfaces, and the
  catalogs state `video` in one change: a `video` presentation that any one of
  them rejected would be unusable.
- **Video has no reading path.** No converter admits it, so `read_resource`
  refuses its bytes as undecodable text and `view` classes it opaque: a video the
  Agent obtains is a deliverable, never citable evidence.
- **Playback is qualified by deterministic tests, not by a platform.** Resolving
  a descriptor, or a frame a test blocks, does not prove that a platform plays in
  a given browser; whether Chrome, Safari or iOS plays a given provider's player
  is the provider's and the browser's behavior, and browser player subresources
  and redirects are not backend DNS-pinned acquisition or an absolute
  browser-egress guarantee. A player that fails leaves the link out.
