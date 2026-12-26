# ADR 0016 — Resources, Artifacts, Materialization, and Lineage Adoption

**Domain**: Agent Harness, Context & Tools

## Status

Accepted and implemented. Every Run byte is served through one owner-scoped Run-resource surface over the Blob Plane, reading separates mutable Agentspace paths from immutable Resources, public Web acquisition runs behind provider-neutral seams, Published Artifacts use structured parent-only authority and register as adoptable Session Resources, and video Artifacts and links render safely without loosening HTML sanitization.

## Context

A Run works across two planes of bytes: **Resources** (immutable, content-addressed, owner-scoped blobs in the
Run Blob Plane, [ADR 0010](0010-separate-run-blob-plane-from-operational-state.md): uploads, fetched pages,
captures, tool attachments, spills, Published Artifacts) and the mutable **Agentspace**
([ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)). Blurring
them breaks third-party image links in stored answers, makes models retype large files for `bash`, breaks
follow-ups that name earlier handles, turns prose links into publications and couples tool schemas to Web
search vendors.

## Decision

### 1. Split Reading Surface: `read`, `read_resource`, and `materialize`

Reading separates the two planes, so no argument depends on the kind of target: `read` takes an Agentspace
path, `read_resource` a `resource_id` or public `url` (a `url` read registers the Resource), and `materialize`
copies a Resource into the Agentspace (`original` bytes by default or extracted text), only under `sandbox`. A
tool's contract version and schema digest are pinned at acceptance; drift ends as `tool_contract_changed`.

- **Lines and literal `find`**: both readers split on LF like `rg`; `find` is case-folded, whitespace-collapsed
  literal matching that is not Evidence (cite by reading at an `offset`).
- **Evidence and Children**: continuations always name `read_resource`, and a Child given `read` keeps it.
- **Materialization is a write**: rooted path, quota, never `skills/`, and a receipt only, so bytes never enter
  model context; citations still name the immutable Resource.

Parameters and formats are in [Resource Reading](../resource-reading.md).

### 2. One Owner-Scoped Read Surface and Held Images

- **Single resolver and origin**: any owned `(run_id, resource_id)`, upload, publication or fetched, resolves
  in one place; there is no positional attachment route.
- **No foreign images**: `GET /web/api/runs/{run_id}/resources/{resource_id}` serves held bytes (SVG under an
  inert CSP). An Answer's HTML loads no image from another site: a recorded external source is pointed at our
  origin and any other becomes a link, so third-party URL expiry never breaks history. Link-card covers and
  video posters do load from outside ([Security](../security.md#images-in-an-answer)).
- **Held Images**: an image a Run holds appears in the answer only when the model places
  `![label](evidence:<id>)`, which the result of `view` and of the browser's `screenshot` names beside the
  pixels; it is checked against the Run's own rows and is an observation, not a citable source. An answer
  is kept as long as its Run, so the Run holds what its answer shows: an image of an earlier turn is adopted
  (§4) where the answer places it.

### 3. Public Web Resource Acquisition and Provider-Neutral Web Sources

- **Host-attested acquisition**: `read_resource(url)` and `view(url)` normalize the URL, admit only public
  HTTP(S) targets (no credentials in the URL, pinned DNS, every redirect revalidated, no HTTPS downgrade,
  bounded responses), persist the bytes before the tool settles and then admit Evidence. One normalized URL
  reuses its first snapshot across the Run and its Children; failures pin nothing; recovery does not refetch.
  Raw `bash`/`curl` output is not citable.
- **Provider-neutral Search and Extract** (`engine/web_sources`): ordered Search and Extract chains in the
  pinned Model Bindings ([ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md)),
  direct HTTP before hosted extraction or a browser render. `search_web` exposes only neutral intent (query,
  result count, domain and date filters, effort), stops at the first valid response (empty included) with no
  quality fallback, and cools a refused credential for a minute.

### 4. Lineage Adoption and Published Products as Resources

- **Lazy adoption**: a later Run of the same owner and Session adopts earlier Resources (fetched bodies, tool
  attachments, Published Artifacts, adopted Resources) on first use, which is a read, a view, a copy or an
  image its answer places, gated by `answer.generation.lineage_adoption` (default on).
- **No retroactive reparse**: adoption verifies the origin digest, reuses the stored conversion verbatim,
  registers the Run's own row under the earlier handle and charges this Run's budgets; recovery restores adopted
  rows without re-reading lineage.
- **Published Artifacts are Session Resources** under a deterministic `artifact-…` handle
  ([ADR 0038](0038-an-interactive-report-is-built-by-a-toolkit.md)), so later turns read them or re-attach them
  unchanged in one call.

### 5. Structured Artifact Publication Authority

The Answer is the default deliverable; Published Artifacts are optional separate surfaces guided by capability-gated prompt instructions rather than Host similarity rejections.

- **Parent-only authority**: only a settled parent `attach_artifact` call, binding a path to its content digest
  and label, publishes (Children hold none,
  [ADR 0019](0019-turn-accurate-forking-and-the-carry-point.md)).
- **Closure and correction**: publication cleans citations once, resolves dependencies (`artifact:` links, HTML
  `href`/`src`, declared `sources`) without rewriting authored bytes, sends unresolved references into a bounded
  correction pass and appends omitted roots. It publishes only the bytes attach checked
  ([ADR 0038 §4](0038-an-interactive-report-is-built-by-a-toolkit.md)).

### 6. Video Artifacts, Narrow Autolinking, Video Link Cards, and Reader-Activated Players

- **Video Artifacts** (`.mp4`, `.m4v`, `.mov`, `.webm`) publish as video, stream with range requests and have no
  reading path; inline placement renders a native `<video>` in the answer, never inside the Active HTML frame.
- **Narrow autolinking and link cards**: only explicit `http`/`https` URLs autolink; at settlement a few answer
  links are fetched anonymously (SSRF-guarded, bounded) to make Open Graph video cards, without changing stored
  Markdown or loosening the HTML allowlist.
- **Reader-activated playback**: candidates are matched locally against a bundled oEmbed registry and
  `additional_player_domains`; nothing loads from a provider until the reader presses Play, which parses one
  HTTPS iframe as data through the authenticated `POST /web/api/video-playback`, one player at a time.

## Consequences & Boundaries

- **Durability and safety**: Stored answers keep the images the Run stored on our origin for its retention window; lineage adoption preserves per-Run isolation and budgets; and video playback keeps the HTML sanitizer and Active HTML iframe closed.
- **Accepted residuals**: `materialize` allows an agent-steered Run to move an upload's full bytes into Agentspace in one step (mitigated by sandbox egress policy, [ADR 0122](0122-the-agents-processes-run-in-an-opensandbox-sandbox-and-the-kernel-stays-ours.md)); video validation is header-based and codec playback depends on the reader's browser; external video playback exposes the reader's IP/cookies to the provider only after Play activation; and a Run that attaches a deliverable before failing leaves an unresolved handle in its transcript.
